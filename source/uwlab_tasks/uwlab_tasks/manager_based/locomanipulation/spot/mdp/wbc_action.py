# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import os
import torch
import yaml
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
import onnx
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


@configclass
class WholeBodyActionCfg(ActionTermCfg):
    """Velocity limits and workspace for the frozen Faster controller."""

    class_type: type[ActionTerm] | str = "{DIR}.wbc_action:WholeBodyAction"
    policy_dir: str = MISSING
    """Directory containing policy.yaml and the ONNX model it names (contract v3 or v4)."""
    controller_decimation: int = MISSING
    """Physics steps per controller step."""
    max_velocity: tuple[float, float, float] = (0.5, 0.3, 0.5)
    """Base x and y speed (m/s) and yaw rate (rad/s)."""
    velocity_deadband: float = 0.1
    """Smaller base commands become zero so the controller stands still."""
    max_ee_speed: float = 0.12
    """Gripper goal speed per axis (m/s)."""
    max_ee_turn_rate: float = 0.0
    """Gripper angular speed per axis (rad/s). Zero fixes the orientation."""
    ee_lower: tuple[float, float, float] = (0.51, -0.4, 0.0)
    ee_upper: tuple[float, float, float] = (0.77, 0.4, 0.39)
    ee_home: tuple[float, float, float] = (0.57, 0.0, 0.19)


class WholeBodyNetwork:
    """Batched PufferLib MinGRU using Faster's exported weights on the simulation's Torch stream."""

    def __init__(self, path: str, num_envs: int, device: str):
        graph = onnx.load(path).graph
        weights = {
            item.name: torch.from_numpy(onnx.numpy_helper.to_array(item).copy()).to(device)
            for item in graph.initializer
        }
        self.encoder = weights["policy.encoder.encoder.weight"], weights["policy.encoder.encoder.bias"]
        self.layers = [weights[node.input[1]] for node in graph.node if node.op_type == "MatMul"]
        self.head = weights["action_mean.weight"], weights["action_mean.bias"]
        self.joint_offsets = weights["joint_offsets"]
        self.hidden = torch.zeros(len(self.layers), num_envs, self.layers[0].shape[0], device=device)

    def __call__(self, obs: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.linear(obs, *self.encoder)
        for hidden, layer in zip(self.hidden, self.layers):
            value, gate, highway = (x @ layer).chunk(3, dim=1)
            value = torch.where(value >= 0.0, value + 0.5, value.sigmoid())
            hidden.lerp_(value, gate.sigmoid())
            x = torch.lerp(x, hidden, highway.sigmoid())
        return torch.nn.functional.linear(x, *self.head)


class WholeBodyAction(ActionTerm):
    """Drives Spot through a frozen whole-body controller exported by Faster.

    The actions are the base velocity (x, y, yaw), the velocity of the gripper goal (x, y, z) and, when
    :attr:`~.WholeBodyActionCfg.max_ee_turn_rate` is set, its angular velocity.

    Gripper quantities are in the controller's task frame: gravity aligned, yawing with the base, with its horizontal
    origin at the base and its vertical origin at the commanded body height above the floor.
    """

    cfg: WholeBodyActionCfg

    def __init__(self, cfg: WholeBodyActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        with open(os.path.join(cfg.policy_dir, "policy.yaml")) as file:
            contract = yaml.safe_load(file)
        model = os.path.join(cfg.policy_dir, contract["model"]["file"])
        assert contract["contract_version"] in (3, 4)
        period = contract["control"]["period_s"]
        assert math.isclose(period, cfg.controller_decimation * env.physics_dt)
        assert env.cfg.decimation % cfg.controller_decimation == 0
        self._dt = period

        names = [name.replace("arm_", "arm0_") for name in contract["outputs"]["actions_output"]["layout"]]
        self._joint_ids, _ = self._asset.find_joints(names, preserve_order=True)
        self._gripper_id = self._asset.find_bodies("arm0_link_fngr")[0][0]
        self._wrist_id = self._asset.find_bodies("arm0_link_wr1")[0][0]

        def tensor(values):
            return torch.tensor(values, dtype=torch.float32, device=self.device)

        self._network = WholeBodyNetwork(model, self.num_envs, self.device)
        self.height = contract["observations"]["height_command"]
        self._gait = contract["gait"]
        self._phase_offsets = tensor(self._gait["phase_offsets"])
        self._leg_scales = tensor(contract["actions"]["scales"])
        self._leg_offsets = tensor(contract["actions"]["reference_joint_positions"])
        self._arm_scale = contract["arm_step"]["delta_scale"]
        ee = contract["ee_command"]
        self._ee_speed = sum(ee["speed_range"]) / 2
        self._turn_radius = ee.get("turn_radius", 0.0)
        self._lead = sum(ee["lead_range_s"]) / 2
        self._twist_clip = tensor(ee["twist_clip"]).repeat_interleave(3)
        front = next(pose for pose in ee["goal_poses"] if pose["index"] == 56)
        self._ee_home_quat = math_utils.normalize(tensor(front["quaternion"]))
        self._velocity_scale = tensor(cfg.max_velocity)
        self._ee_lower, self._ee_upper = tensor(cfg.ee_lower), tensor(cfg.ee_upper)
        self._ee_home = tensor(cfg.ee_home)
        # body height and body roll and pitch commands stay at their deployment values
        self._body_command = tensor([self.height, *contract["observations"]["base_orientation_command"]]).repeat(
            self.num_envs, 1
        )
        self._stow = torch.zeros(self.num_envs, 1, device=self.device)

        self._raw_actions = torch.zeros(self.num_envs, self.action_dim, device=self.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self._last_output = torch.zeros(self.num_envs, len(names), device=self.device)
        self._targets = torch.zeros_like(self._last_output)
        self.ee_goal = self._ee_home.repeat(self.num_envs, 1)
        self.ee_goal_quat = self._ee_home_quat.repeat(self.num_envs, 1)
        self.restored_memory: torch.Tensor | None = None
        self._start_pos = torch.zeros_like(self.ee_goal)
        self._start_quat = self.ee_goal_quat.clone()
        self._elapsed = torch.zeros(self.num_envs, 1, device=self.device)
        self._duration = torch.ones(self.num_envs, 1, device=self.device)
        self._phase = torch.zeros(self.num_envs, 1, device=self.device)
        self._starting = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._counter = env.cfg.decimation

    @property
    def action_dim(self) -> int:
        return 9 if self.cfg.max_ee_turn_rate else 6

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        """Base velocity command and gripper goal velocity."""
        return self._processed_actions

    def to_task_frame(self, pos_w: torch.Tensor) -> torch.Tensor:
        """Express world positions in the controller's task frame."""
        root_pose = self._asset.data.root_link_pose_w.torch
        pos = math_utils.quat_apply_inverse(math_utils.yaw_quat(root_pose[:, 3:]), pos_w - root_pose[:, :3])
        pos[:, 2] = pos_w[:, 2] - self._env.scene.env_origins[:, 2] - self.height
        return pos

    @property
    def ee_pos(self) -> torch.Tensor:
        """Measured gripper position in the task frame."""
        return self.to_task_frame(self._asset.data.body_link_pos_w.torch[:, self._gripper_id])

    @property
    def ee_quat(self) -> torch.Tensor:
        """Measured wrist orientation in the task frame."""
        yaw_quat = math_utils.yaw_quat(self._asset.data.root_link_pose_w.torch[:, 3:])
        wrist_quat = self._asset.data.body_link_quat_w.torch[:, self._wrist_id]
        return math_utils.quat_mul(math_utils.quat_conjugate(yaw_quat), wrist_quat)

    def process_actions(self, actions: torch.Tensor):
        assert (
            self._counter == self._env.cfg.decimation
        ), "The physics backend skipped controller steps; set sim.use_newton_actuators=False."
        self._counter = 0
        self._raw_actions[:] = actions
        actions = actions.clamp(-1.0, 1.0)
        velocity = actions[:, :3] * self._velocity_scale
        moving = torch.linalg.norm(velocity, dim=1, keepdim=True) >= self.cfg.velocity_deadband
        self._processed_actions[:, :3] = velocity * moving
        self._processed_actions[:, 3:6] = actions[:, 3:6] * self.cfg.max_ee_speed
        self._processed_actions[:, 6:] = actions[:, 6:] * self.cfg.max_ee_turn_rate

    def apply_actions(self):
        if self._counter % self.cfg.controller_decimation == 0:
            self._run_controller()
        self._counter += 1
        self._asset.set_joint_position_target_index(target=self._targets, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None):
        env_ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[env_ids] = 0.0
        self._processed_actions[env_ids] = 0.0
        self._network.hidden[:, env_ids] = 0.0
        self._last_output[env_ids] = 0.0
        self._phase[env_ids] = 0.0
        self.ee_goal[env_ids] = self._ee_home
        self.ee_goal_quat[env_ids] = self._ee_home_quat
        # the approach to the first goal starts at the gripper pose measured by the next controller step
        self._starting[env_ids] = True
        if self.restored_memory is not None:
            memory = self.restored_memory[env_ids]
            layers, _, size = self._network.hidden.shape
            (
                hidden,
                self._last_output[env_ids],
                self._phase[env_ids],
                self.ee_goal[env_ids],
                self.ee_goal_quat[env_ids],
            ) = memory.split([layers * size, self._last_output.shape[1], 1, 3, 4], dim=1)
            self._network.hidden[:, env_ids] = hidden.unflatten(1, (layers, size)).transpose(0, 1)
            self._starting[env_ids] = False
            self._elapsed[env_ids] = self._duration[env_ids]

    def memory(self) -> torch.Tensor:
        """What a restored robot needs to carry on: network state, last output, gait phase and gripper goal."""
        return torch.cat(
            [*self._network.hidden, self._last_output, self._phase, self.ee_goal, self.ee_goal_quat], dim=1
        )

    def _run_controller(self):
        data = self._asset.data
        root_vel = data.root_link_vel_w.torch
        yaw_quat = math_utils.yaw_quat(data.root_link_pose_w.torch[:, 3:])
        gripper_vel = data.body_link_lin_vel_w.torch[:, self._gripper_id]
        gripper_offset = data.body_link_pos_w.torch[:, self._gripper_id] - data.root_link_pose_w.torch[:, :3]
        yaw_rate = root_vel[:, 3:] * torch.tensor([0.0, 0.0, 1.0], device=self.device)

        ee_pos = self.ee_pos
        ee_quat = self.ee_quat
        ee_lin_vel = math_utils.quat_apply_inverse(
            yaw_quat, gripper_vel - root_vel[:, :3] - torch.linalg.cross(yaw_rate, gripper_offset)
        )
        ee_lin_vel[:, 2] = gripper_vel[:, 2]
        ee_ang_vel = data.body_link_ang_vel_w.torch[:, self._wrist_id] - yaw_rate

        twist = self._reference_twist(ee_pos, ee_quat)
        velocity = self._processed_actions[:, :3]

        joint_pos = data.joint_pos.torch[:, self._joint_ids]

        obs = torch.cat(
            [
                data.root_link_ang_vel_b.torch,
                data.projected_gravity_b.torch,
                velocity,
                joint_pos - self._network.joint_offsets,
                data.joint_vel.torch[:, self._joint_ids],
                self._last_output[:, :12],
                self._body_command,
                self._foot_heights(velocity),
                ee_pos,
                self._columns(ee_quat),
                ee_lin_vel,
                math_utils.quat_apply_inverse(yaw_quat, ee_ang_vel),
                twist,
                self.ee_goal,
                self._columns(self.ee_goal_quat),
                self._last_output[:, 12:],
                self._stow,
            ],
            dim=1,
        )
        self._last_output = self._network(obs)
        self._phase = (self._phase + self._gait["frequency"] * self._dt) % 1.0

        legs = self._last_output[:, :12] * self._leg_scales + self._leg_offsets
        arm = joint_pos[:, 12:] + self._last_output[:, 12:].clamp(-1.0, 1.0) * self._arm_scale
        limits = data.joint_pos_limits.torch[:, self._joint_ids]
        self._targets = torch.cat([legs, arm], dim=1).clamp(limits[..., 0], limits[..., 1])
        self._targets[:, -1] = 0.0  # the controller keeps the jaw closed

    def _reference_twist(self, ee_pos: torch.Tensor, ee_quat: torch.Tensor) -> torch.Tensor:
        """Twist closing the gap to the reference one look-ahead later.

        After a reset the reference interpolates from the measured pose to the goal at the controller's trained speed.
        From then on it is the goal.
        """
        starting = self._starting.unsqueeze(1)
        self._start_pos = torch.where(starting, ee_pos, self._start_pos)
        self._start_quat = torch.where(starting, ee_quat, self._start_quat)
        turn = math_utils.quat_box_minus(self.ee_goal_quat, self._start_quat)
        distance = torch.maximum(
            torch.linalg.norm(self.ee_goal - self._start_pos, dim=1, keepdim=True),
            self._turn_radius * torch.linalg.norm(turn, dim=1, keepdim=True),
        )
        self._duration = torch.where(starting, (distance / self._ee_speed).clamp_min(self._dt), self._duration)
        self._elapsed = torch.where(starting, 0.0, self._elapsed) + self._dt
        self._starting[:] = False

        # Like the harness, time the initial approach before integrating the first command.
        self.ee_goal.add_(self._processed_actions[:, 3:6], alpha=self._dt).clamp_(self._ee_lower, self._ee_upper)
        if self.cfg.max_ee_turn_rate:
            self.ee_goal_quat = math_utils.quat_box_plus(self.ee_goal_quat, self._processed_actions[:, 6:] * self._dt)
            turn = math_utils.quat_box_minus(self.ee_goal_quat, self._start_quat)
        alpha = ((self._elapsed + self._lead) / self._duration).clamp_max(1.0)
        pos = torch.lerp(self._start_pos, self.ee_goal, alpha)
        quat = math_utils.quat_box_plus(self._start_quat, turn * alpha)
        error = torch.cat([pos - ee_pos, math_utils.quat_box_minus(quat, ee_quat)], dim=1)
        return (error / self._lead).clamp(-self._twist_clip, self._twist_clip)

    def _foot_heights(self, velocity: torch.Tensor) -> torch.Tensor:
        theta = (self._phase - self._phase_offsets) % 1.0
        swing = self._gait["swing_fraction"]
        lift = torch.where(theta < swing, torch.sin(torch.pi * theta / swing), 0.0)
        moving = torch.linalg.norm(velocity, dim=1, keepdim=True) >= self._gait["standing_velocity_threshold"]
        return self._gait["foot_radius"] + self._gait["foot_height_max"] * lift * moving

    @staticmethod
    def _columns(quat: torch.Tensor) -> torch.Tensor:
        return math_utils.matrix_from_quat(quat)[..., :2].transpose(1, 2).flatten(1)
