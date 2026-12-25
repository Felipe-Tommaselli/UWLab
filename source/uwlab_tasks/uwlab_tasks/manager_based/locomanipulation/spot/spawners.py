# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""A rod held in Spot's gripper and the socket it goes into, made of primitives."""

from __future__ import annotations

from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils

if TYPE_CHECKING:
    from pxr import Usd

ROD_RADIUS = 0.008
ROD_LENGTH = 0.12
ROD_TIP = (0.32, 0.0, 0.0)
"""Tip of the rod in the frame of the wrist link, which it extends forward."""

HOLE_WIDTH = 0.02
SOCKET_WIDTH = 0.10
SOCKET_DEPTH = 0.05


def spawn_spot_with_rod(prim_path: str, cfg: sim_utils.UsdFileCfg, *args, **kwargs) -> Usd.Prim:
    """Spawn Spot with a rod fixed to its wrist, as if the closed jaw held it."""
    prim = sim_utils.spawn_from_usd(prim_path, cfg, *args, **kwargs)
    rod = sim_utils.CylinderCfg(
        radius=ROD_RADIUS,
        height=ROD_LENGTH,
        axis="X",
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.5, 0.1)),
    )
    for robot in sim_utils.find_matching_prims(prim_path) or [prim]:
        path = f"{robot.GetPath()}/arm0_link_wr1/rod"
        rod.func(path, rod, translation=(ROD_TIP[0] - ROD_LENGTH / 2, *ROD_TIP[1:]))
    return prim


@sim_utils.clone
def spawn_socket(prim_path: str, cfg: sim_utils.CuboidCfg, translation=None, orientation=None, **kwargs) -> Usd.Prim:
    """Spawn four walls around a square hole. The origin is the center of the hole's rim."""
    prim = sim_utils.create_prim(prim_path, "Xform", translation=translation, orientation=orientation)
    wall = (SOCKET_WIDTH - HOLE_WIDTH) / 2
    offset = (HOLE_WIDTH + wall) / 2
    walls = [
        ((wall, SOCKET_WIDTH), (offset, 0.0)),
        ((wall, SOCKET_WIDTH), (-offset, 0.0)),
        ((HOLE_WIDTH, wall), (0.0, offset)),
        ((HOLE_WIDTH, wall), (0.0, -offset)),
    ]
    for index, (size, center) in enumerate(walls):
        box = cfg.replace(size=(*size, SOCKET_DEPTH), rigid_props=None, func=sim_utils.spawn_cuboid)
        box.func(f"{prim_path}/wall_{index}", box, translation=(*center, -SOCKET_DEPTH / 2))
    sim_utils.define_rigid_body_properties(prim_path, cfg.rigid_props)
    return prim
