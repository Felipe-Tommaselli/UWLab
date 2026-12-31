# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import NIST_BOARD, ROD_16MM

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def ee_position(env: ManagerBasedEnv, action_name: str) -> torch.Tensor:
    """Measured gripper position in the whole-body controller's task frame."""
    return env.action_manager.get_term(action_name).ee_pos


def ee_goal_position(env: ManagerBasedEnv, action_name: str) -> torch.Tensor:
    """Gripper goal currently commanded to the whole-body controller, in its task frame."""
    return env.action_manager.get_term(action_name).ee_goal


def base_link_lin_vel(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Linear velocity of the base frame origin in the base frame, which is the velocity Spot reports.

    Isaac Lab's ``base_lin_vel`` is the velocity of the center of mass.
    """
    return env.scene[asset_cfg.name].data.root_link_lin_vel_b.torch


def ee_orientation(env: ManagerBasedEnv, action_name: str) -> torch.Tensor:
    """First two columns of the measured wrist rotation in the task frame."""
    quat = env.action_manager.get_term(action_name).ee_quat
    return math_utils.matrix_from_quat(quat)[..., :2].transpose(1, 2).flatten(1)


def smoothed_action(env: ManagerBasedEnv, action_name: str) -> torch.Tensor:
    """Command in effect, between -1 and 1."""
    return env.action_manager.get_term(action_name).smoothed_actions


def ee_goal_orientation(env: ManagerBasedEnv, action_name: str) -> torch.Tensor:
    """First two columns of the commanded wrist rotation in the task frame."""
    quat = env.action_manager.get_term(action_name).ee_goal_quat
    return math_utils.matrix_from_quat(quat)[..., :2].transpose(1, 2).flatten(1)


def asset_position(env: ManagerBasedEnv, action_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Position of an asset in the task frame."""
    return env.action_manager.get_term(action_name).to_task_frame(env.scene[asset_cfg.name].data.root_pos_w.torch)


def goal_position(env: ManagerBasedEnv, action_name: str) -> torch.Tensor:
    """Horizontal position of the goal, which is the environment origin, in the task frame."""
    return env.action_manager.get_term(action_name).to_task_frame(env.scene.env_origins)[:, :2]


def goal_axis(env: ManagerBasedEnv) -> torch.Tensor:
    """Heading of the goal, which is the x axis of the environment, in the orientation of the task frame."""
    yaw = math_utils.yaw_quat(env.scene["robot"].data.root_link_quat_w.torch)
    return math_utils.quat_apply_inverse(yaw, yaw.new_tensor([1.0, 0.0, 0.0]).expand(env.num_envs, 3))


def seat_from_rod(env: ManagerBasedEnv) -> torch.Tensor:
    """Offset from the tip of the rod to the seat of the hole, in the orientation of the task frame."""
    tip, _ = ROD_16MM.assembled_offset.apply(env.scene["rod"])
    seat, _ = NIST_BOARD.assembled_offset.apply(env.scene["nistboard"])
    yaw = math_utils.yaw_quat(env.scene["robot"].data.root_link_pose_w.torch[:, 3:])
    return math_utils.quat_apply_inverse(yaw, seat - tip)


def rod_from_wrist(env: ManagerBasedEnv) -> torch.Tensor:
    """Position of the rod in the wrist frame."""
    robot, rod = env.scene["robot"], env.scene["rod"].data.root_pos_w.torch
    wrist = robot.data.body_link_pose_w.torch[:, robot.find_bodies("arm0_link_wr1")[0][0]]
    return math_utils.quat_apply_inverse(wrist[:, 3:], rod - wrist[:, :3])


def asset_axis_w(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, axis: int) -> torch.Tensor:
    """Direction of one of the axes of an asset in the world frame."""
    return math_utils.matrix_from_quat(env.scene[asset_cfg.name].data.root_quat_w.torch)[..., axis]


def asset_axis(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg, axis: int) -> torch.Tensor:
    """Direction of one of the axes of an asset in the task frame."""
    yaw = math_utils.yaw_quat(env.scene["robot"].data.root_link_pose_w.torch[:, 3:])
    return math_utils.quat_apply_inverse(yaw, asset_axis_w(env, asset_cfg, axis))


def asset_velocity(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Linear and angular velocity of an asset over the floor, in the orientation of the task frame."""
    yaw = math_utils.yaw_quat(env.scene["robot"].data.root_link_pose_w.torch[:, 3:])
    data = env.scene[asset_cfg.name].data
    linear = math_utils.quat_apply_inverse(yaw, data.root_lin_vel_w.torch)
    return torch.cat([linear, math_utils.quat_apply_inverse(yaw, data.root_ang_vel_w.torch)], dim=1)


def action_ignored(env: ManagerBasedEnv, action_name: str) -> torch.Tensor:
    """One while the controller ignores the actions after a reset."""
    return env.action_manager.get_term(action_name).ignores_actions.float().unsqueeze(1)
