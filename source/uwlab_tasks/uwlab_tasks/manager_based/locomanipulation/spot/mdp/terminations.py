# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

from ..spawners import HOLE_WIDTH, SOCKET_DEPTH
from .observations import rod_tip_in_socket

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def rod_inserted(
    env: ManagerBasedRLEnv,
    depth: float,
    rod_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="arm0_link_wr1"),
) -> torch.Tensor:
    """Terminate when the tip of the held rod is inside the hole, below its rim by the given depth."""
    tip = rod_tip_in_socket(env, rod_cfg)
    inside = tip[:, :2].abs().amax(dim=1) < HOLE_WIDTH / 2
    return inside & (tip[:, 2] < -depth) & (tip[:, 2] > -SOCKET_DEPTH)
