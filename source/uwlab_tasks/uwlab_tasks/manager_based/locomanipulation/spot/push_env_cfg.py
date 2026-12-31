# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from uwlab_tasks.manager_based.manipulation.nist import mdp as nist_mdp

from . import mdp
from .reach_env_cfg import SpotReachSceneCfg
from .sgs_env_cfg import (
    GOAL_CFG,
    ObservationsCfg,
    SGSEventCfg,
    SGSTerminationsCfg,
    SpotSGSEnvCfg,
    mocap,
    object_friction,
    object_reset,
    reset_bank,
    robot_reset,
)

if TYPE_CHECKING:
    from pxr import Usd

GRIPPER = {"x": (0.55, 0.8), "y": (-0.3, 0.3), "z": (-0.2, 0.3), "pitch": (0.0, 1.0)}


def arrow(color: tuple[float, float, float]) -> sim_utils.ConeCfg:
    """An arrow head along x. Half of it sinks into the surface it lies on."""
    return sim_utils.ConeCfg(
        radius=0.12, height=0.3, axis="X", visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)
    )


@sim_utils.clone
def spawn_box(prim_path: str, cfg: sim_utils.CuboidCfg, translation=None, orientation=None, **kwargs) -> "Usd.Prim":
    """Spawn the box with an arrow on top, which shows its heading."""
    prim = sim_utils.spawn_cuboid(prim_path, cfg, translation, orientation)
    # Newton hides the collision shape of an object that also has visual ones
    sim_utils.spawn_cuboid(f"{prim_path}/box", sim_utils.CuboidCfg(size=cfg.size, visual_material=cfg.visual_material))
    sim_utils.spawn_cone(f"{prim_path}/arrow", arrow((0.9, 0.1, 0.1)), translation=(0.0, 0.0, cfg.size[2] / 2))
    return prim


@configclass
class PushSceneCfg(SpotReachSceneCfg):
    goal = GOAL_CFG
    # in front of the box at the goal, whose arrow then points at it
    goal_arrow = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/GoalArrow",
        spawn=arrow((0.1, 0.9, 0.1)),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.45, 0.0, 0.0)),
    )
    object = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=sim_utils.CuboidCfg(
            func=spawn_box,
            size=(0.5, 0.5, 0.5),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(),
            mass_props=sim_utils.MassPropertiesCfg(mass=8.0),
            # the priority makes the friction of the box count, instead of the larger one of the floor
            collision_props=[sim_utils.UsdPhysicsCollisionCfg(), MujocoCollisionCfg(priority=1)],
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.4),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.5, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.25)),
    )


@configclass
class PushObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        goal_axis = ObsTerm(func=mdp.goal_axis, noise=mocap(0.005, 0.02))

    @configclass
    class CriticCfg(PolicyCfg):
        time_left = ObsTerm(func=nist_mdp.time_left)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class PushTerminationsCfg(SGSTerminationsCfg):
    success = DoneTerm(
        func=mdp.object_at_goal,
        params={"asset_cfg": SceneEntityCfg("object"), "distance": 0.15, "speed": 0.1, "hold_s": 1.0, "max_turn": 0.26},
    )


@configclass
class PushEventCfg(SGSEventCfg):
    object_mass = EventTerm(
        func=base_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": (4.0, 12.0),
            "operation": "abs",
        },
    )
    object_friction = object_friction((0.3, 0.6))
    reset_positioning = reset_bank(
        {
            "behind": [object_reset(1.0, (0.0, 0.0), yaw=0.2), *robot_reset((0.75, 1.0), 0.3, 0.2, GRIPPER)],
            "turn": [object_reset(0.1, (0.0, 0.0)), *robot_reset((0.8, 1.3), math.pi, 0.5, GRIPPER)],
            "around": [object_reset(1.0, (0.0, 0.0)), *robot_reset((0.8, 1.3), math.pi, 0.5, GRIPPER)],
            "anywhere": [object_reset(1.5, (0.0, 0.0)), *robot_reset((2.0, 4.0), math.pi, math.pi, GRIPPER)],
        },
        ["robot", "object"],
        {"rests": mdp.object_rests_unsolved},
    )


@configclass
class SpotPushEnvCfg(SpotSGSEnvCfg):
    """Push a box on the floor to the goal and turn it to the heading of the goal."""

    scene: PushSceneCfg = PushSceneCfg(num_envs=4096, env_spacing=8.0)
    observations: PushObservationsCfg = PushObservationsCfg()
    terminations: PushTerminationsCfg = PushTerminationsCfg()
    events: PushEventCfg = PushEventCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 20.0
        # 150 Hz physics learns the box in about 20% less time than 200 Hz (two seeds each)
        self.sim.dt = 1 / 150
        self.decimation = 15
        self.sim.render_interval = self.actions.wbc.controller_decimation = 3
        for name in ("spot_hip", "spot_knee"):
            self.scene.robot.actuators[name].max_delay = 1


@configclass
class SpotPushEnvCfg_PLAY(SpotPushEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.play("anywhere")
