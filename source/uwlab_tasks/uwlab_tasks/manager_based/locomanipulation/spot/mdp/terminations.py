# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg

from .observations import asset_axis_w, rod_from_wrist

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class object_at_goal(ManagerTermBase):
    """Terminate when an object has rested near the goal, which is the environment origin, for a while.

    With a level axis, that axis of the object must also be horizontal within the tilt (rad). With a largest turn (rad),
    the x axis of the object must also point along the x axis of the environment.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: torch.Tensor | None = None):
        self.steps[slice(None) if env_ids is None else env_ids] = 0

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        distance: float,
        speed: float,
        hold_s: float,
        level_axis: int | None = None,
        max_tilt: float = 0.2,
        max_turn: float | None = None,
    ) -> torch.Tensor:
        data = env.scene[asset_cfg.name].data
        offset = data.root_pos_w.torch - env.scene.env_origins
        there = torch.linalg.norm(offset[:, :2], dim=1) < distance
        there &= torch.linalg.norm(data.root_lin_vel_w.torch, dim=1) < speed
        if level_axis is not None:
            there &= asset_axis_w(env, asset_cfg, level_axis)[:, 2].abs() < max_tilt
        if max_turn is not None:
            there &= asset_axis_w(env, asset_cfg, 0)[:, 0] > math.cos(max_turn)
        self.steps = torch.where(there, self.steps + 1, 0)
        return there & (self.steps * env.step_dt >= hold_s - 1e-6)


def rod_lost(env: ManagerBasedRLEnv, distance_range: tuple[float, float]) -> torch.Tensor:
    """Terminate when the rod left the jaw or was pushed too far into it, because the jaw never opens to grasp it again."""
    distance = torch.linalg.norm(rod_from_wrist(env), dim=1)
    return (distance < distance_range[0]) | (distance > distance_range[1])
