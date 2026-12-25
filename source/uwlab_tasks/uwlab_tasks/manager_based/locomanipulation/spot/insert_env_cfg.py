# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from uwlab_tasks.manager_based.manipulation.newton_safety import solver_blowup
from uwlab_tasks.manager_based.manipulation.nist.mdp.events import reset_strategy_chooser

from . import mdp
from .reach_env_cfg import ARM_READY, SPOT_WBC_CFG, EventCfg, SpotReachEnvCfg, SpotReachSceneCfg, TerminationsCfg
from .spawners import SOCKET_DEPTH, SOCKET_WIDTH, spawn_socket, spawn_spot_with_rod


def _rod() -> SceneEntityCfg:
    return SceneEntityCfg("robot", body_names="arm0_link_wr1")


def _place(radius_range: tuple[float, float], height_range: tuple[float, float]) -> list[EventTerm]:
    params = {"radius_range": radius_range, "height_range": height_range, "rod_cfg": _rod()}
    return [EventTerm(func=mdp.place_socket_near_rod, mode="reset", params=params)]


@configclass
class SpotInsertSceneCfg(SpotReachSceneCfg):
    robot: ArticulationCfg = SPOT_WBC_CFG.replace(spawn=SPOT_WBC_CFG.spawn.replace(func=spawn_spot_with_rod))
    socket = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Socket",
        spawn=sim_utils.CuboidCfg(
            func=spawn_socket,
            size=(SOCKET_WIDTH, SOCKET_WIDTH, SOCKET_DEPTH),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(kinematic_enabled=True),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.6, 0.3)),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(1.0, 0.0, 0.6)),
    )


@configclass
class ActionsCfg:
    wbc = mdp.WholeBodyActionCfg(
        asset_name="robot",
        policy_dir="../spot-wbc/policies/wrist",
        controller_decimation=4,
        max_ee_turn_rate=0.5,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Everything here is measured on the robot or commanded to it."""

        socket_position = ObsTerm(
            func=mdp.asset_position,
            params={"action_name": "wbc", "asset_cfg": SceneEntityCfg("socket")},
            noise=Unoise(n_min=-0.002, n_max=0.002),
        )
        ee_position = ObsTerm(
            func=mdp.ee_position, params={"action_name": "wbc"}, noise=Unoise(n_min=-0.002, n_max=0.002)
        )
        ee_orientation = ObsTerm(
            func=mdp.ee_orientation, params={"action_name": "wbc"}, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        ee_goal_position = ObsTerm(func=mdp.ee_goal_position, params={"action_name": "wbc"})
        ee_goal_orientation = ObsTerm(func=mdp.ee_goal_orientation, params={"action_name": "wbc"})
        base_lin_vel = ObsTerm(func=mdp.base_link_lin_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.05, n_max=0.05))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.02, n_max=0.02))
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class RewardsCfg:
    success = RewTerm(func=mdp.is_terminated_term, weight=200.0, params={"term_keys": "success"})
    approach = RewTerm(func=mdp.rod_distance_tanh, weight=0.5, params={"std": 1.0, "rod_cfg": _rod()})
    align = RewTerm(func=mdp.rod_distance_tanh, weight=0.5, params={"std": 0.05, "rod_cfg": _rod()})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    fail = RewTerm(
        func=mdp.is_terminated_term, weight=-50.0, params={"term_keys": ["solver_blowup", "tipped", "collapsed"]}
    )


@configclass
class InsertTerminationsCfg(TerminationsCfg):
    solver_blowup = DoneTerm(func=solver_blowup)
    success = DoneTerm(func=mdp.rod_inserted, params={"depth": 0.04, "rod_cfg": _rod()})


@configclass
class InsertEventCfg(EventCfg):
    reset_base = None
    reset_joints = None
    push = None
    reset_positioning = EventTerm(
        func=mdp.settled_reset_accumulator,
        mode="reset",
        params={
            "reset_term": EventTerm(
                func=reset_strategy_chooser,
                mode="reset",
                params={
                    "strategies": {
                        "inserted": _place((0.0, 0.001), (-0.035, -0.005)),
                        "above": _place((0.0, 0.03), (0.005, 0.06)),
                        "near": _place((0.03, 0.35), (0.02, 0.25)),
                        "far": _place((0.8, 2.0), (-0.2, 0.3)),
                    }
                },
            ),
            "settle_terms": [
                EventTerm(
                    func=mdp.reset_root_state_uniform,
                    mode="reset",
                    params={"pose_range": {"yaw": (-3.14, 3.14)}, "velocity_range": {}},
                ),
                EventTerm(func=mdp.reset_joints_to_poses, mode="reset", params={"poses": [ARM_READY]}),
            ],
            "reset_assets": ["robot", "socket"],
            "buffer_size": 8192,
            "ee_goal_box": ((0.51, -0.4, 0.0), (0.77, 0.4, 0.39)),
            "ee_euler_range": ((-0.05, 1.52, -0.7), (0.05, 1.62, 0.7)),
            "level_fraction": 0.25,
            "settle_time_s": 6.0,
            "placements": 4,
            "clearance": (0.5, 0.4),
            "socket_height_range": (0.42, 0.72),
        },
    )


@configclass
class SpotInsertEnvCfg(SpotReachEnvCfg):
    """Insert a held rod into a socket by commanding a frozen whole-body controller at 10 Hz."""

    scene: SpotInsertSceneCfg = SpotInsertSceneCfg(num_envs=2048, env_spacing=6.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands = None
    rewards: RewardsCfg = RewardsCfg()
    terminations: InsertTerminationsCfg = InsertTerminationsCfg()
    events: InsertEventCfg = InsertEventCfg()

    # AssemblyNewtonEnv: a rod jammed in the hole can still blow up the solver, which then resets
    physics_collision_asset_names: tuple[str, ...] = ()
    physics_failure_reward_rate: float = -50.0
    physics_internal_velocity_clamp: bool = True

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 12.0


@configclass
class SpotInsertEnvCfg_PLAY(SpotInsertEnvCfg):
    """Every episode starts far from the socket."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        params = self.events.reset_positioning.params
        params["buffer_size"] = 32
        params["sgs"] = False
        params["reset_term"].params["strategies"] = {"far": params["reset_term"].params["strategies"]["far"]}
