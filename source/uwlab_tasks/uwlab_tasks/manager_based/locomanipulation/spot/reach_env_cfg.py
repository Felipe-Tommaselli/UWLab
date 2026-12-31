# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import VisualizerCfg
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import PresetCfg

from . import mdp

##
# Pre-defined configs
##
from uwlab_assets.robots.spot.arm_spot import SPOT_WITH_ARM_CFG  # isort: skip

# Spot's own standing pose, from which the controller takes over.
STAND = {".*_hx": 0.0, ".*_hy": 0.81, ".*_kn": -1.59}
ARM_STOWED = {
    "arm0_sh0": 0.0,
    "arm0_sh1": -3.1415,
    "arm0_el0": 3.1415,
    "arm0_el1": 1.5655,
    "arm0_wr0": 0.0,
    "arm0_wr1": -1.5655,
    "arm0_f1x": 0.0,
}
ARM_READY = {
    "arm0_sh0": 0.0,
    "arm0_sh1": -0.9,
    "arm0_el0": 1.8,
    "arm0_el1": 0.0,
    "arm0_wr0": -0.9,
    "arm0_wr1": 0.0,
    "arm0_f1x": 0.0,
}

SPOT_WBC_CFG: ArticulationCfg = SPOT_WITH_ARM_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
"""Spot with the joint gains and latency identified for the spot-wbc digital twin."""
SPOT_WBC_CFG.spawn.activate_contact_sensors = False
SPOT_WBC_CFG.spawn.articulation_props.enabled_self_collisions = False
SPOT_WBC_CFG.init_state.pos = (0.0, 0.0, 0.52)
SPOT_WBC_CFG.init_state.joint_pos = {**STAND, **ARM_STOWED}
SPOT_WBC_CFG.actuators["spot_hip"] = SPOT_WBC_CFG.actuators["spot_hip"].replace(
    max_delay=2, stiffness={".*_hx": 69.0, ".*_hy": 62.25}, damping=1.875
)
SPOT_WBC_CFG.actuators["spot_knee"] = SPOT_WBC_CFG.actuators["spot_knee"].replace(
    max_delay=2, stiffness=56.95, damping=2.0
)
SPOT_WBC_CFG.actuators["spot_arm"] = ImplicitActuatorCfg(
    joint_names_expr=["arm0.*"],
    stiffness={
        "arm0_sh0": 612.0,
        "arm0_sh1": 147.9,
        "arm0_el0": 181.6,
        "arm0_el1": 77.5,
        "arm0_wr0": 88.7,
        "arm0_wr1": 81.6,
        "arm0_f1x": 16.0,
    },
    damping={"arm0_(sh0|el0)": 10.2, "arm0_sh1": 15.3, "arm0_(el1|wr0|wr1)": 2.04, "arm0_f1x": 0.32},
    armature={"arm0_(sh0|sh1|el0|el1|wr0|wr1)": 0.01, "arm0_f1x": 0.001},
    # torque limits of the Spot Arm manual
    joint_effort_limit={"arm0_(sh0|sh1|el0)": 90.0, "arm0_(el1|wr0|wr1)": 23.0, "arm0_f1x": 11.0},
)


@configclass
class PhysicsCfg(PresetCfg):
    # Contacts as stiff as in the controller's training. Softer ones let the feet creep until a standing robot falls.
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=180,
            nconmax=64,
            cone="pyramidal",
            impratio=10,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=1,
        default_shape_cfg=NewtonShapeCfg(ke=5.0e4, kd=5.0e2, mu=0.75),
    )
    ovphysx = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    default = newton_mjwarp


@configclass
class SpotReachSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.0, dynamic_friction=1.0),
    )
    robot: ArticulationCfg = SPOT_WBC_CFG
    sky_light = AssetBaseCfg(prim_path="/World/skyLight", spawn=sim_utils.DomeLightCfg(intensity=1500.0))


@configclass
class ActionsCfg:
    wbc = mdp.RelicActionCfg(
        asset_name="robot",
        policy_dir="../spot-wbc/policies/relic",
        controller_decimation=4,
        max_velocity=(0.8, 0.5, 0.8),
        max_ee_speed=0.3,
        ee_home=None,
    )


@configclass
class CommandsCfg:
    target = mdp.WorldTargetCommandCfg(
        asset_name="robot",
        action_name="wbc",
        resampling_time_range=(10.0, 10.0),
        distance_range=(0.3, 2.5),
        height_range=(0.62, 0.93),
        debug_vis=True,
    )


@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        """Everything here is measured on the robot or commanded to it."""

        target_position = ObsTerm(func=mdp.generated_commands, params={"command_name": "target"})
        ee_position = ObsTerm(
            func=mdp.ee_position, params={"action_name": "wbc"}, noise=Unoise(n_min=-0.005, n_max=0.005)
        )
        ee_goal_position = ObsTerm(func=mdp.ee_goal_position, params={"action_name": "wbc"})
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
    reach_coarse = RewTerm(func=mdp.target_distance_tanh, weight=1.0, params={"command_name": "target", "std": 1.0})
    reach_fine = RewTerm(func=mdp.target_distance_tanh, weight=2.0, params={"command_name": "target", "std": 0.1})
    on_target = RewTerm(func=mdp.on_target, weight=2.0, params={"command_name": "target"})
    settle = RewTerm(
        func=mdp.base_command_near_target,
        weight=-4.0,
        params={"command_name": "target", "action_name": "wbc", "std": 0.2},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    terminated = RewTerm(func=mdp.is_terminated, weight=-50.0)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    tipped = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.7})
    collapsed = DoneTerm(func=mdp.root_height_below_minimum, params={"minimum_height": 0.3})


@configclass
class EventCfg:
    payload = EventTerm(
        func=mdp.add_rear_payload,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="body"),
            "mass_range": (0.0, 5.0),
            "offset": (-0.30, 0.0, 0.125),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={"pose_range": {"yaw": (-3.14, 3.14)}, "velocity_range": {}},
    )
    reset_joints = EventTerm(func=mdp.reset_joints_to_poses, mode="reset", params={"poses": [ARM_READY]})
    push = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(4.0, 8.0),
        params={"velocity_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3)}},
    )


@configclass
class SpotReachEnvCfg(ManagerBasedRLEnvCfg):
    """Walk and reach a point in the world by commanding a frozen whole-body controller at 10 Hz."""

    scene: SpotReachSceneCfg = SpotReachSceneCfg(num_envs=2048, env_spacing=6.0)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self):
        self.sim.dt = 0.005  # 200 Hz physics, 50 Hz controller, 10 Hz policy
        self.decimation = 20
        self.sim.render_interval = 4
        self.episode_length_s = 10.0
        self.sim.physics = PhysicsCfg()
        self.sim.visualizer_cfgs = VisualizerCfg(eye=(6.5, -6.5, 4.5))
        # Newton-run actuators step the whole decimation loop at once, which would skip the 50 Hz controller
        self.sim.use_newton_actuators = False


@configclass
class SpotReachEnvCfg_PLAY(SpotReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 16
        self.observations.policy.enable_corruption = False
        self.events.push = None
