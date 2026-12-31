# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import itertools
import math
import numpy as np
import torch
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from . import mdp
from .reach_env_cfg import SpotReachSceneCfg
from .sgs_env_cfg import (
    GOAL_CFG,
    SGSEventCfg,
    SGSTerminationsCfg,
    SpotSGSEnvCfg,
    object_friction,
    object_reset,
    reset_bank,
    robot_reset,
)

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from pxr import Usd

# Cross-section (radius, height) of the hollow car tire of https://sumo.rai-inst.com: a tread and two side walls, whose
# lip can be hooked. That one weighs 15.3 kg.
RADIUS, WIDTH = 0.338, 0.35
TREAD = ((0.312, -0.13), (0.331, -0.13), (RADIUS, -0.10), (RADIUS, 0.10), (0.331, 0.13), (0.312, 0.13))
WALL = ((0.246, 0.13), (0.331, 0.13), (0.305, WIDTH / 2), (0.246, WIDTH / 2))
SECTIONS = (TREAD, WALL, tuple((radius, -height) for radius, height in WALL))
MASS_RANGE = (5.0, 16.0)
SECTORS, ARC_POINTS = 6, 8

GRIPPER = {"x": (0.55, 0.85), "y": (-0.3, 0.3), "z": (-0.35, 0.2), "pitch": (0.0, math.pi / 2)}
# pointing down, with the fingertip between the floor and the top of a flat tire
LOW_GRIPPER = {"x": (0.55, 0.85), "y": (-0.2, 0.2), "z": (-0.3, 0.0), "pitch": (0.8, math.pi / 2)}


@sim_utils.clone
def spawn_tire(
    prim_path: str, cfg: sim_utils.MeshCylinderCfg, translation=None, orientation=None, **kwargs
) -> "Usd.Prim":
    """Spawn a tire made of convex pieces, with its axis along z."""
    from pxr import UsdGeom, UsdPhysics

    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    for section, sector in itertools.product(range(len(SECTIONS)), range(SECTORS)):
        angles = np.linspace(sector, sector + 1, ARC_POINTS) * 2 * math.pi / SECTORS
        points = [(r * math.cos(a), r * math.sin(a), z) for a in angles for r, z in SECTIONS[section]]
        count = len(SECTIONS[section])
        faces = [list(range(count))[::-1], list(range(len(points) - count, len(points)))]
        for start in range(0, len(points) - count, count):
            faces += [
                [start + i, start + j, start + j + count, start + i + count]
                for i, j in zip(range(count), [*range(1, count), 0])
            ]
        path = f"{prim_path}/piece_{section}_{sector}"
        mesh = UsdGeom.Mesh.Define(prim.GetStage(), path)
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr(sum(faces, []))
        mesh.CreateSubdivisionSchemeAttr("none")
        mesh.CreateDisplayColorAttr([(0.05, 0.05, 0.05) if sector else (0.9, 0.6, 0.1)])
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        sim_utils.apply_collision_properties(path, cfg.collision_props)
    material = f"{prim_path}/material"
    cfg.physics_material.func(material, cfg.physics_material)
    sim_utils.bind_physics_material(prim_path, material)
    sim_utils.define_mass_properties(prim_path, cfg.mass_props)
    sim_utils.define_rigid_body_properties(prim_path, cfg.rigid_props)
    return prim


@configclass
class TireSceneCfg(SpotReachSceneCfg):
    goal = GOAL_CFG
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.MeshCylinderCfg(
            func=spawn_tire,
            radius=RADIUS,
            height=WIDTH,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=MASS_RANGE[0]),
            collision_props=[sim_utils.UsdPhysicsCollisionCfg(), MujocoCollisionCfg(priority=1)],
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.15, dynamic_friction=1.0),
        ),
    )


@configclass
class TireTerminationsCfg(SGSTerminationsCfg):
    success = DoneTerm(
        func=mdp.object_at_goal,
        params={"asset_cfg": SceneEntityCfg("object"), "distance": 0.3, "speed": 0.1, "hold_s": 1.0, "level_axis": 2},
    )


FLAT = ((WIDTH / 2, WIDTH / 2), (0.0, 0.0))
TILTED = ((math.hypot(RADIUS, WIDTH / 2),) * 2, (0.1, 1.1))
UPRIGHT = ((RADIUS, RADIUS), (math.pi / 2, math.pi / 2))


PROPPED = ("leaning", "lifted")


def _hooked() -> list[EventTerm]:
    """The hand points into the hole of a flat tire."""
    return [object_reset(0.1, *FLAT), *robot_reset((-0.2, 0.2), math.pi, 0.3, LOW_GRIPPER, hand=True)]


def tire_propped(env: "ManagerBasedRLEnv", env_ids: torch.Tensor) -> torch.Tensor:
    """Accept leaning and lifted starts only if the tire is off the floor."""
    chooser = env.event_manager.get_term_cfg("reset_positioning").params["reset_term"].func
    expected = torch.tensor([name in PROPPED for name in chooser.names], device=env.device)[chooser.term_samples]
    tilted = mdp.asset_axis_w(env, SceneEntityCfg("object"), 2)[:, 2].abs() < math.cos(0.1)
    return (tilted | ~expected)[env_ids]


@configclass
class TireEventCfg(SGSEventCfg):
    object_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": MASS_RANGE,
            "operation": "abs",
        },
    )
    object_friction = object_friction((0.3, 1.15))
    push = EventTerm(
        func=base_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(2.0, 4.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )
    push_object = EventTerm(
        func=base_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(2.0, 4.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}, "asset_cfg": SceneEntityCfg("object")},
    )
    reset_positioning = reset_bank(
        {
            "upright": [object_reset(1.0, *UPRIGHT), *robot_reset((0.8, 1.2), math.pi, 0.3, GRIPPER)],
            "leaning": [
                object_reset(0.1, *TILTED),
                *robot_reset((0.0, 0.35), 0.5, 0.2, LOW_GRIPPER, falling_axis=2, hand=True),
            ],
            "lifted": _hooked(),
            "hooked": _hooked(),
            "near": [object_reset(0.5, *FLAT), *robot_reset((0.7, 1.3), math.pi, 0.5, GRIPPER)],
            "anywhere": [object_reset(1.0, *FLAT), *robot_reset((1.0, 2.0), math.pi, math.pi, GRIPPER)],
        },
        ["robot", "object"],
        {"rests": mdp.object_rests_unsolved, "propped": tire_propped},
        explored=("lifted",),
    )


@configclass
class SpotTireEnvCfg(SpotSGSEnvCfg):
    """Stand a car tire up and bring it to the goal."""

    scene: TireSceneCfg = TireSceneCfg(num_envs=4096, env_spacing=8.0)
    terminations: TireTerminationsCfg = TireTerminationsCfg()
    events: TireEventCfg = TireEventCfg()

    def __post_init__(self):
        super().__post_init__()
        # a hand inside the tire makes many contacts
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 320
        # the tire is symmetric around its axis
        self.observations.policy.object_axis.params["axis"] = 2
        self.observations.critic.object_axis.params["axis"] = 2


@configclass
class SpotTireEnvCfg_PLAY(SpotTireEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.play("anywhere")
