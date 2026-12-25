# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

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
