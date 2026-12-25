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


def reset_joints_to_poses(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice,
    poses: list[dict[str, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Reset to the default joint positions, overridden by one of the given poses drawn per environment."""
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.default_joint_pos.torch[env_ids].clone()
    choice = torch.randint(len(poses), (joint_pos.shape[0],), device=env.device)
    for index, pose in enumerate(poses):
        joint_ids, _ = asset.find_joints(list(pose), preserve_order=True)
        rows = (choice == index).nonzero()
        joint_pos[rows, joint_ids] = torch.tensor(list(pose.values()), device=env.device)
    asset.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
    asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(joint_pos), env_ids=env_ids)
