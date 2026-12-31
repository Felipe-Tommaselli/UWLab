# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared setup of the contact tasks: sparse success reward and success-guided resets, as in the NIST tasks."""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import mdp as base_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import GaussianNoiseCfg, NoiseModelWithAdditiveBiasCfg, UniformNoiseCfg

from uwlab_tasks.manager_based.manipulation.newton_safety import solver_blowup
from uwlab_tasks.manager_based.manipulation.nist import mdp as nist_mdp

from . import mdp
from .reach_env_cfg import ARM_READY, STAND, EventCfg, SpotReachEnvCfg, TerminationsCfg

ARM_LINKS = "arm0_(sh0|sh1|el0|el1|wr0|wr1)"

GOAL_CFG = AssetBaseCfg(
    prim_path="{ENV_REGEX_NS}/Goal",
    spawn=sim_utils.CylinderCfg(
        radius=0.15, height=0.002, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.1))
    ),
)
"""Mark of the goal on the floor, which nothing collides with."""


def object_friction(mu_range: tuple[float, float]) -> EventTerm:
    """Draw the friction of each part of the object, which has the priority over the floor and the robot."""
    return EventTerm(
        func=base_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "static_friction_range": mu_range,
            "dynamic_friction_range": mu_range,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )


def kick(asset: str, axes: tuple[str, ...], speed: float) -> EventTerm:
    """Change the velocity of an asset (m/s and rad/s, per axis) every few seconds."""
    return EventTerm(
        func=base_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(2.0, 4.0),
        params={"velocity_range": {axis: (-speed, speed) for axis in axes}, "asset_cfg": SceneEntityCfg(asset)},
    )


def object_reset(
    xy: float, z: tuple[float, float], roll: tuple[float, float] = (0.0, 0.0), yaw: float = math.pi
) -> EventTerm:
    """Drop the object anywhere in a square around the goal."""
    pose = {"x": (-xy, xy), "y": (-xy, xy), "z": z, "roll": roll, "yaw": (-yaw, yaw)}
    return EventTerm(
        func=base_mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": pose, "velocity_range": {}, "asset_cfg": SceneEntityCfg("object")},
    )


def robot_reset(
    distance: tuple[float, float],
    bearing: float,
    heading: float,
    gripper: dict,
    target: str = "object",
    falling_axis: int | None = None,
    hand: bool = False,
) -> list[EventTerm]:
    """Solve a random gripper pose, then put the robot, or its hand, around the target."""
    return [
        EventTerm(
            func=base_mdp.reset_root_state_uniform, mode="reset", params={"pose_range": {}, "velocity_range": {}}
        ),
        EventTerm(
            func=base_mdp.reset_joints_by_offset,
            mode="reset",
            params={"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)},
        ),
        EventTerm(
            func=nist_mdp.reset_ee_pose_uniform,
            mode="reset",
            params={
                "robot_ik_cfg": SceneEntityCfg("robot", joint_names=[ARM_LINKS], body_names="arm0_link_wr1"),
                "pose_range": gripper,
                "ik_iterations": 25,
            },
        ),
        EventTerm(
            func=mdp.reset_root_around_asset,
            mode="reset",
            params={
                "target_cfg": SceneEntityCfg(target),
                "distance_range": distance,
                "bearing_range": (-bearing, bearing),
                "heading_range": (-heading, heading),
                "falling_axis": falling_axis,
                "hand_cfg": SceneEntityCfg("robot", body_names="arm0_link_fngr") if hand else None,
            },
        ),
    ]


def reset_bank(
    strategies: dict[str, list[EventTerm]],
    reset_assets: list[str],
    conditions: dict,
    explored: tuple[str, ...] = (),
) -> EventTerm:
    """NIST reset bank over the given strategies, sampled by success rate."""
    return EventTerm(
        func=nist_mdp.reset_accumulator,
        mode="reset",
        params={
            "reset_term": EventTerm(
                func=mdp.settled_strategy_chooser, mode="reset", params={"strategies": strategies, "explored": explored}
            ),
            "reset_assets": reset_assets,
            "acceptance_conditions": {"stands": mdp.robot_stands, **conditions},
            "balanced": True,
            "sgs": True,
            # NIST keeps 100 episodes of each of 32768 states, which 2048 robots would need 900 iterations to refresh
            "buffer_size": 4096,
            "monitor_history_len": 10,
        },
    )


@configclass
class ActionsCfg:
    wbc = mdp.RelicActionCfg(
        asset_name="robot",
        policy_dir="../spot-wbc/policies/relic",
        controller_decimation=4,
        max_velocity=(0.8, 0.5, 0.8),
        max_ee_speed=0.6,
        max_ee_turn_rate=1.5,
        smoothing=0.8,
        max_delay=3,  # 60 ms for the motion capture, the network and the policy
        ee_lower=(0.50, -0.45, -0.50),
        ee_upper=(0.90, 0.45, 0.55),
        ee_home=None,
    )


def mocap(std: float, bias: float) -> NoiseModelWithAdditiveBiasCfg:
    """Jitter of the motion capture, plus an error in the placement of the markers that stays for the episode."""
    return NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(std=std), bias_noise_cfg=UniformNoiseCfg(n_min=-bias, n_max=bias)
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        ee_position = ObsTerm(func=mdp.ee_position, params={"action_name": "wbc"})
        ee_orientation = ObsTerm(func=mdp.ee_orientation, params={"action_name": "wbc"})
        ee_goal_position = ObsTerm(func=mdp.ee_goal_position, params={"action_name": "wbc"})
        ee_goal_orientation = ObsTerm(func=mdp.ee_goal_orientation, params={"action_name": "wbc"})
        base_lin_vel = ObsTerm(func=mdp.base_link_lin_vel)
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)
        goal_position = ObsTerm(func=mdp.goal_position, params={"action_name": "wbc"}, noise=mocap(0.002, 0.01))
        object_position = ObsTerm(
            func=mdp.asset_position,
            params={"action_name": "wbc", "asset_cfg": SceneEntityCfg("object")},
            noise=mocap(0.002, 0.01),
        )
        object_axis = ObsTerm(
            func=mdp.asset_axis, params={"asset_cfg": SceneEntityCfg("object"), "axis": 0}, noise=mocap(0.005, 0.02)
        )
        object_velocity = ObsTerm(
            func=mdp.asset_velocity, params={"asset_cfg": SceneEntityCfg("object")}, noise=mocap(0.05, 0.0)
        )
        last_action = ObsTerm(func=mdp.last_action)
        smoothed_action = ObsTerm(func=mdp.smoothed_action, params={"action_name": "wbc"})

        def __post_init__(self):
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        time_left = ObsTerm(func=nist_mdp.time_left)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """The terms and weights of the NIST tasks."""

    action_magnitude = RewTerm(func=nist_mdp.action_l2_clamped, weight=-1e-5)
    action_rate = RewTerm(func=nist_mdp.action_rate_l2_clamped, weight=-1e-4)
    joint_vel = RewTerm(
        func=nist_mdp.joint_vel_l2_clamped,
        weight=-1e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[ARM_LINKS])},
    )
    success_reward = RewTerm(func=nist_mdp.is_terminated_term, weight=100.0, params={"term_keys": ["success"]})
    # a fall costs as much as a success is worth, unlike in the NIST tasks, whose robot cannot fall
    fail = RewTerm(
        func=nist_mdp.is_terminated_term, weight=-100.0, params={"term_keys": ["solver_blowup", "tipped", "collapsed"]}
    )


@configclass
class SGSTerminationsCfg(TerminationsCfg):
    """Each task adds its success term."""

    # spot-wbc hands the robot over to the controller of Boston Dynamics at this angle
    tipped = DoneTerm(func=base_mdp.bad_orientation, params={"limit_angle": math.radians(30)})
    solver_blowup = DoneTerm(func=solver_blowup)


@configclass
class SGSEventCfg(EventCfg):
    reset_base = None
    reset_joints = None
    # kicks below 0.8 never make the robot fall, so there would be nothing to learn from them
    push = kick("robot", ("x", "y", "z", "roll", "pitch", "yaw"), 1.0)
    push_object = kick("object", ("x", "y"), 0.3)
    reset_positioning: EventTerm = None


@configclass
class SpotSGSEnvCfg(SpotReachEnvCfg):
    """Base of the tasks solved from sparse success with success-guided resets."""

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands = None
    rewards: RewardsCfg = RewardsCfg()
    terminations: SGSTerminationsCfg = SGSTerminationsCfg()
    events: SGSEventCfg = SGSEventCfg()
    # AssemblyNewtonEnv
    physics_collision_asset_names: tuple[str, ...] = ()
    physics_failure_reward_rate: float = -1.0
    physics_internal_velocity_clamp: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 15.0
        # the critic keeps the exact poses
        self.observations.policy.enable_corruption = True
        self.scene.robot.init_state.joint_pos = {**STAND, **ARM_READY}
        # a solver blow-up is finite but enormous for a step before it is caught
        for group in (self.observations.policy, self.observations.critic):
            for term in vars(group).values():
                if isinstance(term, ObsTerm) and term.clip is None:
                    term.clip = (-10.0, 10.0)

    def play(self, strategy: str):
        """Every episode starts as the robot would find the task."""
        self.scene.num_envs = 16
        params = self.events.reset_positioning.params
        params["buffer_size"] = 32
        params["sgs"] = False
        strategies = params["reset_term"].params["strategies"]
        params["reset_term"].params["strategies"] = {strategy: strategies[strategy]}
