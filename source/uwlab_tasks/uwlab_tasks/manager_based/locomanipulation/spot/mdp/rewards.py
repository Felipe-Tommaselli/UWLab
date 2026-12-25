# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

from .observations import rod_tip_in_socket

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def target_distance_tanh(env: ManagerBasedRLEnv, command_name: str, std: float) -> torch.Tensor:
    """Reward the gripper for being close to the target."""
    return 1.0 - torch.tanh(env.command_manager.get_term(command_name).distance / std)


def on_target(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Reward the gripper for staying within the success distance."""
    term = env.command_manager.get_term(command_name)
    return (term.distance < term.cfg.success_distance).float()


def base_command_near_target(env: ManagerBasedRLEnv, command_name: str, action_name: str, std: float) -> torch.Tensor:
    """Penalize commanding the base to move the closer the gripper is to the target, so the robot settles there."""
    speed = torch.linalg.norm(env.action_manager.get_term(action_name).processed_actions[:, :3], dim=1)
    return speed * (1.0 - torch.tanh(env.command_manager.get_term(command_name).distance / std))


def rod_distance_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    rod_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="arm0_link_wr1"),
) -> torch.Tensor:
    """Reward the tip of the held rod for being close to the hole."""
    return 1.0 - torch.tanh(torch.linalg.norm(rod_tip_in_socket(env, rod_cfg), dim=1) / std)
