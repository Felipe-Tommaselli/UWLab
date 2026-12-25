# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from ..spawners import ROD_TIP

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


def ee_goal_orientation(env: ManagerBasedEnv, action_name: str) -> torch.Tensor:
    """First two columns of the commanded wrist rotation in the task frame."""
    quat = env.action_manager.get_term(action_name).ee_goal_quat
    return math_utils.matrix_from_quat(quat)[..., :2].transpose(1, 2).flatten(1)


def asset_position(env: ManagerBasedEnv, action_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Position of an asset in the task frame."""
    return env.action_manager.get_term(action_name).to_task_frame(env.scene[asset_cfg.name].data.root_pos_w.torch)


def rod_tip_w(env: ManagerBasedEnv, rod_cfg: SceneEntityCfg) -> torch.Tensor:
    """Tip of the held rod in the world frame."""
    wrist = env.scene[rod_cfg.name].data.body_link_pose_w.torch[:, rod_cfg.body_ids].view(-1, 7)
    tip = torch.tensor(ROD_TIP, device=env.device).expand(len(wrist), -1)
    return wrist[:, :3] + math_utils.quat_apply(wrist[:, 3:], tip)


def rod_tip_in_socket(
    env: ManagerBasedEnv,
    rod_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="arm0_link_wr1"),
    socket_cfg: SceneEntityCfg = SceneEntityCfg("socket"),
) -> torch.Tensor:
    """Tip of the held rod relative to the center of the hole's rim, in the socket frame."""
    socket = env.scene[socket_cfg.name].data
    offset = rod_tip_w(env, rod_cfg) - socket.root_pos_w.torch
    return math_utils.quat_apply_inverse(socket.root_quat_w.torch, offset)
