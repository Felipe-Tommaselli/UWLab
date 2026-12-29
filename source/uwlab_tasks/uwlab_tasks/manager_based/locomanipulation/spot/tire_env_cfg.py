# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
import numpy as np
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
from .sgs_env_cfg import GOAL_CFG, SGSEventCfg, SGSTerminationsCfg, SpotSGSEnvCfg, object_reset, reset_bank, robot_reset

if TYPE_CHECKING:
    from pxr import Usd

# The size of the car tire of https://sumo.rai-inst.com, which weighs 15.3 kg. A search over commands could only stand up
# lighter ones through the controller (spot-wbc/benchmark/tire_feasibility.py).
RADIUS, HOLE_RADIUS, WIDTH = 0.339, 0.2, 0.175
MASS_RANGE = (5.0, 8.0)
SECTORS, ARC_POINTS = 8, 8

GRIPPER = {"x": (0.55, 0.85), "y": (-0.3, 0.3), "z": (-0.35, 0.2), "pitch": (0.0, math.pi / 2)}
# low enough for a falling tire to end up leaning on the arm
LOW_GRIPPER = {**GRIPPER, "z": (-0.35, -0.15)}


@sim_utils.clone
def spawn_tire(
    prim_path: str, cfg: sim_utils.MeshCylinderCfg, translation=None, orientation=None, **kwargs
) -> "Usd.Prim":
    """Spawn a ring made of convex sectors, with its axis along z."""
    from pxr import UsdGeom, UsdPhysics

    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    stage = prim.GetStage()
    count = ARC_POINTS + 2
    faces = [list(range(count - 1, -1, -1)), list(range(count, 2 * count))]
    faces += [[i, (i + 1) % count, (i + 1) % count + count, i + count] for i in range(count)]
    for sector in range(SECTORS):
        start, stop = 2 * math.pi * sector / SECTORS, 2 * math.pi * (sector + 1) / SECTORS
        angles = np.concatenate([np.linspace(start, stop, ARC_POINTS), [stop, start]])
        radii = np.array([RADIUS] * ARC_POINTS + [HOLE_RADIUS] * 2)
        ring = np.stack([radii * np.cos(angles), radii * np.sin(angles)], axis=1)
        points = np.concatenate([np.c_[ring, np.full(count, z)] for z in (-WIDTH / 2, WIDTH / 2)])
        path = f"{prim_path}/sector_{sector}"
        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr(points.tolist())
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
TILTED = ((RADIUS, RADIUS), (0.3, math.pi - 0.3))
UPRIGHT = ((RADIUS, RADIUS), (math.pi / 2, math.pi / 2))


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
    reset_positioning = reset_bank(
        {
            "upright": [object_reset(1.0, *UPRIGHT), *robot_reset((0.8, 1.2), math.pi, 0.3, GRIPPER)],
            "leaning": [object_reset(0.1, *TILTED), *robot_reset((0.7, 1.1), 0.5, 0.2, LOW_GRIPPER, falling_axis=2)],
            "anywhere": [object_reset(1.0, *FLAT), *robot_reset((1.0, 2.0), math.pi, math.pi, GRIPPER)],
        },
        ["robot", "object"],
        {"rests": mdp.object_rests_unsolved},
    )


@configclass
class SpotTireEnvCfg(SpotSGSEnvCfg):
    """Stand a car tire up and bring it to the goal."""

    scene: TireSceneCfg = TireSceneCfg(num_envs=2048, env_spacing=8.0)
    terminations: TireTerminationsCfg = TireTerminationsCfg()
    events: TireEventCfg = TireEventCfg()

    def __post_init__(self):
        super().__post_init__()
        # the tire is symmetric around its axis
        self.observations.policy.object_axis.params["axis"] = 2
        self.observations.critic.object_axis.params["axis"] = 2


@configclass
class SpotTireEnvCfg_PLAY(SpotTireEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.play("anywhere")
