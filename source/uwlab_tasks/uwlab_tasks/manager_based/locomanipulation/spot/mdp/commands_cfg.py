# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass


@configclass
class WorldTargetCommandCfg(CommandTermCfg):
    """Configuration for gripper targets fixed in the world around the robot."""

    class_type: type[CommandTerm] | str = "{DIR}.commands:WorldTargetCommand"

    asset_name: str = MISSING
    """Name of the robot in the scene."""

    action_name: str = MISSING
    """Name of the whole-body action term that defines the task frame."""

    distance_range: tuple[float, float] = MISSING
    """Horizontal distance from the base when the target is drawn (m)."""

    height_range: tuple[float, float] = MISSING
    """Height above the floor (m)."""

    success_distance: float = 0.05
    """Gripper distance that counts as reaching the target (m)."""

    success_time_s: float = 0.5
    """Time the robot must stand with the gripper on the target to count as a success."""

    target_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/target",
        markers={
            "target": sim_utils.SphereCfg(
                radius=0.05,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.9, 0.1)),
            ),
        },
    )
