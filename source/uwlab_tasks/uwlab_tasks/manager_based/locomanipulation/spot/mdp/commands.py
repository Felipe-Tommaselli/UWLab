# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@configclass
class WorldTargetCommandCfg(CommandTermCfg):
    """World-fixed gripper targets around Spot, in meters."""

    class_type: type[CommandTerm] | str = "{DIR}.commands:WorldTargetCommand"
    asset_name: str = MISSING
    action_name: str = MISSING
    distance_range: tuple[float, float] = MISSING
    """Horizontal distance from the base when the target is drawn."""
    height_range: tuple[float, float] = MISSING
    """Height above the floor."""
    success_distance: float = 0.05
    success_time_s: float = 0.5
    """Time to hold the target with a zero base command."""
    target_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/target",
        markers={
            "target": sim_utils.SphereCfg(
                radius=0.05, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.1))
            ),
        },
    )


class WorldTargetCommand(CommandTerm):
    """Draws a gripper target that stays fixed in the world. The command is its position in the task frame."""

    cfg: WorldTargetCommandCfg

    def __init__(self, cfg: WorldTargetCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        self.target_w = torch.zeros(self.num_envs, 3, device=self.device)
        self.time_on_target = torch.zeros(self.num_envs, device=self.device)
        self.metrics["position_error"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["success"] = torch.zeros(self.num_envs, device=self.device)

    @property
    def _action(self):
        return self._env.action_manager.get_term(self.cfg.action_name)

    @property
    def command(self) -> torch.Tensor:
        return self._action.to_task_frame(self.target_w)

    @property
    def distance(self) -> torch.Tensor:
        """Distance from the gripper to the target."""
        return torch.linalg.norm(self.command - self._action.ee_pos, dim=1)

    def _update_metrics(self):
        distance = self.distance
        standing = self._action.processed_actions[:, :3].abs().sum(dim=1) == 0.0
        on_target = (distance < self.cfg.success_distance) & standing
        self.time_on_target = torch.where(on_target, self.time_on_target + self._env.step_dt, 0.0)
        self.metrics["position_error"][:] = distance
        reached = self.time_on_target >= self.cfg.success_time_s - 1.0e-6
        self.metrics["success"] = torch.maximum(self.metrics["success"], reached.float())

    def _resample_command(self, env_ids: Sequence[int] | slice):
        target = self.robot.data.root_link_pose_w.torch[env_ids, :3].clone()
        sample = torch.rand_like(target)
        distance = torch.lerp(*torch.tensor(self.cfg.distance_range, device=self.device), sample[:, 0])
        angle = 2.0 * math.pi * sample[:, 1]
        target[:, 0] += distance * torch.cos(angle)
        target[:, 1] += distance * torch.sin(angle)
        height = torch.lerp(*torch.tensor(self.cfg.height_range, device=self.device), sample[:, 2])
        target[:, 2] = self._env.scene.env_origins[env_ids, 2] + height
        self.target_w[env_ids] = target
        self.time_on_target[env_ids] = 0.0

    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis and not hasattr(self, "target_visualizer"):
            self.target_visualizer = VisualizationMarkers(self.cfg.target_visualizer_cfg)
        if hasattr(self, "target_visualizer"):
            self.target_visualizer.set_visibility(debug_vis)

    def _debug_vis_callback(self, event):
        self.target_visualizer.visualize(self.target_w)
