# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import os
import torch
from collections.abc import Sequence

import isaaclab.utils.math as math_utils
import onnx
from isaaclab.managers import ActionTerm
from isaaclab.utils import configclass

from .wbc_action import WholeBodyAction, WholeBodyActionCfg

LEGS = [f"{leg}_{joint}" for joint in ("hx", "hy", "kn") for leg in ("fl", "fr", "hl", "hr")]
ARM = ["arm0_sh0", "arm0_sh1", "arm0_el0", "arm0_el1", "arm0_wr0", "arm0_wr1", "arm0_f1x"]
ARM_AXES = ((0, 0, 1), (0, 1, 0), (0, 1, 0), (1, 0, 0), (0, 1, 0), (1, 0, 0))
# order and offsets of the joints in the observation
JOINTS = [ARM[0], *LEGS[:4], ARM[1], *LEGS[4:8], ARM[2], *LEGS[8:], *ARM[3:]]
LEG_OFFSETS = [0.12, -0.12, 0.12, -0.12, 0.5, 0.5, 0.5, 0.5, -1.0, -1.0, -1.0, -1.0]
JOINT_OFFSETS = [0.0, *LEG_OFFSETS[:4], -0.9, *LEG_OFFSETS[4:8], 1.8, *LEG_OFFSETS[8:], 0.0, -0.9, 0.0, -1.54]


@configclass
class RelicActionCfg(WholeBodyActionCfg):
    """Drives the legs with the policy of https://github.com/rai-opensource/relic and the arm with inverse kinematics."""

    class_type: type[ActionTerm] | str = "{DIR}.relic_action:RelicAction"

    height: float = 0.58
    """Body height command (m) and vertical origin of the task frame. The body stays about 7 cm lower."""

    max_hip: float = 0.6
    """Largest hip target (rad), so that the feet never spread to the joint limit of 0.785. Same as spot-wbc."""

    ee_gain: float = 3.0
    """Speed (1/s) at which a measured gripper error is closed."""

    max_goal_lead: float = 0.1
    """Largest distance (m, per axis) of the gripper goal from the measured gripper."""
    max_goal_turn: float = 0.5
    """Largest rotation (rad, per axis) of the gripper goal from the measured gripper."""
    arm_lower: tuple[float, ...] = (-2.44, -2.97, 0.52, -2.62, -1.66, -2.71)
    arm_upper: tuple[float, ...] = (2.97, 0.17, 2.97, 2.62, 1.66, 2.71)
    """Range (rad) of the arm targets: 10 degrees inside the joint limits, 20 for the shoulder, which sags under the
    weight of the arm, and the elbow bent by at least 30."""
    max_joint_lead: tuple[float, ...] = (0.088, 0.365, 0.297, 0.178, 0.156, 0.169)
    """Largest distance (rad) of the arm targets from the measured joints: 60% of the torque limits of the Spot Arm
    manual (90 and 23 Nm), over the joint stiffness. Its wrist clutches slip at the limit."""


class RelicAction(WholeBodyAction):
    """The actions of :class:`WholeBodyAction` on the RELIC policy, which moves only the legs and has no memory."""

    cfg: RelicActionCfg

    def _load_policy(self):
        graph = onnx.load(os.path.join(self.cfg.policy_dir, "policy.onnx")).graph
        weights = {w.name: self._tensor(onnx.numpy_helper.to_array(w)) for w in graph.initializer}
        self._layers = [(weights[f"actor.{i}.weight"], weights[f"actor.{i}.bias"]) for i in (0, 2, 4, 6)]
        self._joint_ids, _ = self._asset.find_joints(LEGS + ARM, preserve_order=True)
        self._obs_joint_ids, _ = self._asset.find_joints(JOINTS, preserve_order=True)
        self._arm_body_ids, _ = self._asset.find_bodies([f"arm0_link_{n[5:]}" for n in ARM[:6]], preserve_order=True)
        self._arm_axes = self._tensor(ARM_AXES)
        self._arm_lower, self._arm_upper = self._tensor(self.cfg.arm_lower), self._tensor(self.cfg.arm_upper)
        self._joint_lead = self._tensor(self.cfg.max_joint_lead)
        self._leg_offsets, self._joint_offsets = self._tensor(LEG_OFFSETS), self._tensor(JOINT_OFFSETS)

        self.height = self.cfg.height
        self._body_home = self._tensor([self.height, 0.0, 0.0])
        self._ee_home_quat = self._tensor([0.0, 0.0, 0.0, 1.0])
        self._last_output = torch.zeros(self.num_envs, len(LEGS), device=self.device)
        self._arm_targets = torch.zeros(self.num_envs, len(ARM), device=self.device)

    def _reset_policy(self, env_ids: Sequence[int] | slice):
        self._last_output[env_ids] = 0.0
        self._arm_targets[env_ids] = self._asset.data.joint_pos.torch[:, self._joint_ids[12:]][env_ids]

    def _run_controller(self):
        data = self._asset.data
        self._move_arm()
        obs = torch.cat(
            [
                data.root_link_lin_vel_b.torch,
                data.root_link_ang_vel_b.torch,
                data.projected_gravity_b.torch,
                self._processed_actions[:, :3],
                self._arm_targets,
                torch.zeros_like(self._last_output),  # targets of a lifted leg
                self._body_command[:, [1, 2, 0]],
                data.joint_pos.torch[:, self._obs_joint_ids] - self._joint_offsets,
                data.joint_vel.torch[:, self._obs_joint_ids],
                self._last_output,
            ],
            dim=1,
        )
        for layer in self._layers[:-1]:
            obs = torch.nn.functional.elu(torch.nn.functional.linear(obs, *layer))
        self._last_output = torch.nn.functional.linear(obs, *self._layers[-1])
        limits = data.joint_pos_limits.torch[:, self._joint_ids]
        targets = torch.cat([0.2 * self._last_output + self._leg_offsets, self._arm_targets], dim=1)
        self._targets = targets.clamp(limits[..., 0], limits[..., 1])
        self._targets[:, :4].clamp_(-self.cfg.max_hip, self.cfg.max_hip)

    def _move_arm(self):
        """Move the arm targets with the gripper goal, and until the measured gripper is there."""
        data = self._asset.data
        twist = torch.zeros(self.num_envs, 6, device=self.device)
        size = 6 if self.cfg.max_ee_turn_rate else 3
        twist[:, :size] = self._processed_actions[:, 3 : 3 + size]
        goal = (self.ee_goal + twist[:, :3] * self._dt).clamp(self._ee_lower, self._ee_upper)
        self.ee_goal = goal.clamp(self.ee_pos - self.cfg.max_goal_lead, self.ee_pos + self.cfg.max_goal_lead)
        goal_quat = math_utils.quat_box_plus(self.ee_goal_quat, twist[:, 3:] * self._dt)
        turn = math_utils.quat_box_minus(goal_quat, self.ee_quat).clamp(-self.cfg.max_goal_turn, self.cfg.max_goal_turn)
        self.ee_goal_quat = math_utils.quat_box_plus(self.ee_quat, turn)
        twist += self.cfg.ee_gain * torch.cat([self.ee_goal - self.ee_pos, turn], dim=1)
        twist = torch.cat([twist[:, :3].clamp(-1.0, 1.0), twist[:, 3:].clamp(-3.0, 3.0)], dim=1)

        yaw_quat = math_utils.yaw_quat(data.root_link_quat_w.torch).unsqueeze(1).expand(-1, 6, -1)
        axes = math_utils.quat_apply(
            data.body_link_quat_w.torch[:, self._arm_body_ids], self._arm_axes.expand_as(yaw_quat[..., :3])
        )
        positions = data.body_link_pos_w.torch
        arms = positions[:, self._gripper_id].unsqueeze(1) - positions[:, self._arm_body_ids]
        columns = [math_utils.quat_apply_inverse(yaw_quat, v) for v in (torch.linalg.cross(axes, arms), axes)]
        jacobian = torch.cat(columns, dim=2).transpose(1, 2)
        gram = jacobian @ jacobian.transpose(1, 2) + 0.05**2 * torch.eye(6, device=self.device)
        step = (jacobian.transpose(1, 2) @ torch.linalg.solve(gram, twist.unsqueeze(2))).squeeze(2) * self._dt

        measured = data.joint_pos.torch[:, self._joint_ids[12:18]]
        targets = (self._arm_targets[:, :6] + step).clamp(self._arm_lower, self._arm_upper)
        self._arm_targets[:, :6] = targets.clamp(measured - self._joint_lead, measured + self._joint_lead)
        self._arm_targets[:, 6] = 0.0  # the jaw stays closed
