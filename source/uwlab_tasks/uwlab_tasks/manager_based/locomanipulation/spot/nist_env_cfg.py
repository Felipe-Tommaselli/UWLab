# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""NIST rod insertion at table height. The rod is loose and only the closed jaw holds it."""

import math
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg
from isaaclab_visualizers.newton import NewtonGLBackendCfg

from uwlab_tasks.manager_based.manipulation.nist import mdp as nist_mdp
from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import Offset
from uwlab_tasks.manager_based.manipulation.nist.factory_assets_cfg import NISTBOARD_CFG, ROD_16MM_DYNAMIC_CFG
from uwlab_tasks.manager_based.manipulation.nist.utils.collision_analyzer_cfg import CollisionAnalyzerCfg
from uwlab_tasks.manager_based.manipulation.nist.utils.rod_spawner import spawn_from_usd_with_collision_approximation

from . import mdp
from .reach_env_cfg import SPOT_WBC_CFG, SpotReachSceneCfg
from .sgs_env_cfg import (
    ActionsCfg,
    ObservationsCfg,
    RewardsCfg,
    SGSEventCfg,
    SGSTerminationsCfg,
    SpotSGSEnvCfg,
    reset_bank,
    robot_reset,
)

if TYPE_CHECKING:
    from pxr import Usd

WRIST = SceneEntityCfg("robot", body_names="arm0_link_wr1")
JAW_SLOPE = 0.152
"""Angle (rad) between the wrist and a rod that lies flat on the lower jaw."""
# the rod points straight down, with its tip at about 0.95 m
PITCH = math.pi / 2 - JAW_SLOPE
GRIPPER = {"x": (0.55, 0.75), "y": (-0.15, 0.15), "z": (0.66, 0.70), "pitch": (PITCH, PITCH)}


def spawn_spot_with_jaw(prim_path: str, cfg: sim_utils.UsdFileCfg, *args, **kwargs) -> "Usd.Prim":
    """Spawn Spot with the jaw split into convex parts, because its convex hulls would fill the mouth."""
    from pxr import Usd, UsdPhysics

    prim = sim_utils.spawn_from_usd(prim_path, cfg, *args, **kwargs)
    for robot in sim_utils.find_matching_prims(prim_path) or [prim]:
        for link in ("arm0_link_wr1", "arm0_link_fngr"):
            for item in Usd.PrimRange(robot.GetPrimAtPath(f"{link}/collisions")):
                item.SetInstanceable(False)
            for item in Usd.PrimRange(robot.GetPrimAtPath(f"{link}/collisions")):
                if item.HasAPI(UsdPhysics.MeshCollisionAPI):
                    UsdPhysics.MeshCollisionAPI(item).CreateApproximationAttr().Set("convexDecomposition")
    return prim


@configclass
class NISTSceneCfg(SpotReachSceneCfg):
    robot = SPOT_WBC_CFG.replace(spawn=SPOT_WBC_CFG.spawn.replace(func=spawn_spot_with_jaw))
    nistboard = NISTBOARD_CFG.replace(init_state=NISTBOARD_CFG.init_state.replace(pos=(0.0, 0.0, 0.9)))
    rod = ROD_16MM_DYNAMIC_CFG


def _pose(target: SceneEntityCfg, root: SceneEntityCfg) -> ObsTerm:
    return ObsTerm(
        func=nist_mdp.target_asset_pose_in_root_asset_frame,
        params={"target_asset_cfg": target, "root_asset_cfg": root, "rotation_repr": "axis_angle"},
    )


@configclass
class NISTObservationsCfg(ObservationsCfg):
    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        goal_position = None
        object_position = None
        object_axis = None
        object_velocity = None
        smoothed_action = None
        rod_pose = _pose(SceneEntityCfg("rod"), WRIST)
        board_pose = _pose(SceneEntityCfg("nistboard"), WRIST)
        seat_from_rod = ObsTerm(func=mdp.seat_from_rod)
        # normalized over a meter, the clearance of 0.1 mm would vanish
        seat_near_rod = ObsTerm(func=mdp.seat_from_rod, clip=(-0.03, 0.03))

    @configclass
    class CriticCfg(PolicyCfg):
        time_left = ObsTerm(func=nist_mdp.time_left)

    @configclass
    class WarmupCfg(ObsGroup):
        """Marks the steps that WarmupPPO leaves out."""

        ignored = ObsTerm(func=mdp.action_ignored, params={"action_name": "wbc"})

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    warmup: WarmupCfg = WarmupCfg()


@configclass
class NISTRewardsCfg(RewardsCfg):
    success_reward = RewTerm(func=nist_mdp.success_reward, weight=100.0)
    fail = RewTerm(
        func=nist_mdp.is_terminated_term,
        weight=-1.0,
        params={"term_keys": ["solver_blowup", "tipped", "collapsed", "rod_lost"]},
    )


@configclass
class NISTTerminationsCfg(SGSTerminationsCfg):
    """The success thresholds of the NIST rod task."""

    progress_context = DoneTerm(
        func=nist_mdp.progress_context, params={"orient_thresh": 0.025, "xy_thresh": 0.0025, "z_thresh": 0.001}
    )
    # reads the result of the term above, which must run first
    success = DoneTerm(func=nist_mdp.assembled_success)
    # it is held at 0.245 m, and 4 mm further in the finger touches the board before the rod is seated
    rod_lost = DoneTerm(func=mdp.rod_lost, params={"distance_range": (0.235, 0.285)})


def _hold_rod() -> list[EventTerm]:
    return [
        *robot_reset((0.0, 0.0), 0.0, math.pi, GRIPPER, "nistboard"),
        EventTerm(
            func=nist_mdp.grasp_held_asset,
            mode="reset",
            params={
                "robot_cfg": SceneEntityCfg("robot"),
                "gripper_coupling": {"arm0_f1x": 1.0},
                "theta_range": (-0.17, -0.16),
            },
        ),
        EventTerm(
            func=nist_mdp.reset_held_asset_in_gripper,
            mode="reset",
            params={
                "holding_body_cfg": WRIST,
                "held_asset_cfg": SceneEntityCfg("rod"),
                # the wrist seen from the rod, which sticks out of the tip of the jaw
                "held_asset_graspable_offset": Offset(pos=(-0.0126, 0.0, 0.2442)),
                "gripper_grasp_offset": Offset(quat=(0.0, -math.sin(PITCH / 2), 0.0, math.cos(PITCH / 2))),
            },
        ),
    ]


@configclass
class NISTEventCfg(SGSEventCfg):
    board = EventTerm(
        func=mdp.board_follows_rod, mode="interval", interval_range_s=(0.0, 0.0), params={"action_name": "wbc"}
    )
    reset_positioning = reset_bank(
        {"inserted": _hold_rod(), "hover": _hold_rod(), "far": _hold_rod()},
        ["robot", "nistboard", "rod"],
        {
            "held": mdp.rod_held_straight,
            "robot_collision_free": CollisionAnalyzerCfg(
                num_points=256,
                max_dist=0.5,
                min_dist=-0.0005,
                asset_cfg=SceneEntityCfg("robot"),
                obstacle_cfgs=[SceneEntityCfg("nistboard")],
            ),
        },
        mdp.board_under_rod_chooser,
    )


@configclass
class SpotNISTRodEnvCfg(SpotSGSEnvCfg):
    """Insert the rod of the NIST board, held at 0.9 m."""

    # Away from the origin float32 positions are too coarse for these stiff contacts: on a 5 m grid the jaw lost 61% of the
    # rods within 6 s, at the origin none. Newton worlds do not collide with each other.
    scene: NISTSceneCfg = NISTSceneCfg(num_envs=1024, env_spacing=0.0)
    observations: NISTObservationsCfg = NISTObservationsCfg()
    # A script inserts 92% of the hovering rods, but none under the noise of an untrained policy with the scales of the other
    # tasks. Here Spot only walks on a full command, and the gripper is slow: 9% at a noise of 0.35, 62% at 0.2.
    actions: ActionsCfg = ActionsCfg(
        wbc=mdp.WholeBodyActionCfg(
            asset_name="robot",
            policy_dir="../spot-wbc/policies/wrist",
            controller_decimation=4,
            max_velocity=(0.3, 0.3, 0.3),
            velocity_deadband=0.3,
            max_ee_speed=0.05,
            max_ee_turn_rate=0.05,
            ee_lower=(0.50, -0.45, -0.50),
            ee_upper=(0.90, 0.45, 0.55),
            ee_home=None,
            warmup_s=1.0,
        )
    )
    rewards: NISTRewardsCfg = NISTRewardsCfg()
    terminations: NISTTerminationsCfg = NISTTerminationsCfg()
    events: NISTEventCfg = NISTEventCfg()
    physics_collision_asset_names: tuple[str, ...] = ("rod", "nistboard")
    physics_contact_solref: tuple[float, float] = (0.005, 1.0)
    physics_static_pair_filter: bool = True
    physics_asset_contact_gap: float = 0.002
    # each bolt has more than 10,000 triangles
    physics_convex_hull_shapes: str = r"NistBoard/collisions/bolt_m(4|8|12|16)$"
    physics_allow_tf32: bool = False

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 16.0
        # the collision analyzer reads it
        self.scene.replicate_physics = True
        # only the viewer spreads the robots out
        self.sim.visualizer_cfgs = VisualizerCfg(
            eye=(2.5, -2.5, 2.0), lookat=(0.0, 0.0, 0.7), backend=NewtonGLBackendCfg(world_spacing=(5.0, 5.0, 0.0))
        )
        self.scene.rod.spawn.func = spawn_from_usd_with_collision_approximation
        self.scene.rod.spawn.collision_approximation = "convexHull"
        self.sim.physics.newton_mjwarp.num_substeps = 2
        self.sim.physics.newton_mjwarp.solver_cfg.njmax = 2304
        self.sim.physics.newton_mjwarp.solver_cfg.nconmax = 512
        self.sim.physics.default = self.sim.physics.newton_mjwarp


@configclass
class SpotNISTRodEnvCfg_PLAY(SpotNISTRodEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.play("far")
