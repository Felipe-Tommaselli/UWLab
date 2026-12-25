# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass


@configclass
class WholeBodyActionCfg(ActionTermCfg):
    """Configuration for commanding a frozen whole-body controller.

    See :class:`WholeBodyAction` for more details.
    """

    class_type: type[ActionTerm] | str = "{DIR}.wbc_action:WholeBodyAction"

    policy_dir: str = MISSING
    """Directory with the controller's single ONNX file and its ``policy.yaml`` (contract version 3 or 4)."""

    controller_decimation: int = MISSING
    """Physics steps per controller step. The controller must run at its trained period."""

    max_velocity: tuple[float, float, float] = (0.5, 0.3, 0.5)
    """Base velocity (x, y in m/s, yaw in rad/s) commanded by a unit action."""

    velocity_deadband: float = 0.1
    """Base commands with a smaller norm become zero, which makes the controller stand still.

    The controller was not trained on moving commands this small.
    """

    max_ee_speed: float = 0.12
    """Gripper goal speed (m/s) per axis commanded by a unit action."""

    max_ee_turn_rate: float = 0.0
    """Gripper goal angular speed (rad/s) per axis commanded by a unit action. Zero fixes the orientation."""

    ee_lower: tuple[float, float, float] = (0.51, -0.4, 0.0)
    """Lower corner of the gripper goal box in the task frame, inside the controller's trained goals."""

    ee_upper: tuple[float, float, float] = (0.77, 0.4, 0.39)
    """Upper corner of the gripper goal box in the task frame."""

    ee_home: tuple[float, float, float] = (0.57, 0.0, 0.19)
    """Gripper goal in the task frame after a reset."""
