# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from uwlab_tasks.manager_based.manipulation.newton_safety import clear_solver
from uwlab_tasks.manager_based.manipulation.nist.assembly_keypoints import NIST_BOARD, ROD_16MM
from uwlab_tasks.manager_based.manipulation.nist.mdp.events import reset_strategy_chooser

from .observations import asset_axis_w, rod_from_wrist

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg

RIM_HEIGHT = 0.024
"""Height (m) of the rim of the hole for the NIST rod over its seat."""


def add_rear_payload(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    mass_range: tuple[float, float],
    offset: tuple[float, float, float],
    asset_cfg: SceneEntityCfg,
):
    """Add a point mass at the harness mount once at startup."""
    robot = env.scene[asset_cfg.name]
    bodies = asset_cfg.body_ids
    rows = slice(None) if env_ids is None else env_ids[:, None]
    mass = robot.data.body_mass.torch[rows, bodies]
    com = robot.data.body_com_pose_b.torch[rows, bodies]
    inertia = robot.data.body_inertia.torch[rows, bodies]
    load = torch.empty_like(mass).uniform_(*mass_range)
    total = mass + load
    delta = com.new_tensor(offset) - com[..., :3]
    com[..., :3] += (load / total).unsqueeze(-1) * delta

    # Parallel-axis theorem about the combined center of mass.
    outer = delta.unsqueeze(-1) * delta.unsqueeze(-2)
    shift = delta.square().sum(-1, keepdim=True).unsqueeze(-1) * torch.eye(3, device=env.device) - outer
    inertia += (mass * load / total).unsqueeze(-1) * shift.flatten(-2)
    robot.set_masses_index(masses=total, body_ids=bodies, env_ids=env_ids)
    robot.set_coms_index(coms=com, body_ids=bodies, env_ids=env_ids)
    robot.set_inertias_index(inertias=inertia, body_ids=bodies, env_ids=env_ids)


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


def reset_root_around_asset(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    target_cfg: SceneEntityCfg,
    distance_range: tuple[float, float],
    bearing_range: tuple[float, float],
    heading_range: tuple[float, float],
    falling_axis: int | None = None,
    hand_cfg: SceneEntityCfg | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Place the robot around an asset and facing it.

    A bearing of zero puts the robot on the far side of the asset from the goal at the environment origin. For a tilted
    disk, given its axis, it is the side to which the disk falls. The heading is the deviation from facing the asset. With a hand, the distance is the one of the hand,
    whose pose must have been solved with the robot at its default pose.
    """
    robot, target = env.scene[asset_cfg.name], env.scene[target_cfg.name]
    origin, center = env.scene.env_origins[env_ids], target.data.root_pos_w.torch[env_ids]
    sample = torch.rand(len(env_ids), 3, device=env.device)
    low, high = torch.tensor([distance_range, bearing_range, heading_range], device=env.device).T
    distance, bearing, heading = (low + (high - low) * sample).unbind(1)
    if falling_axis is None:
        ahead = origin - center
    else:
        ahead = asset_axis_w(env, target_cfg, falling_axis)[env_ids]
        ahead = ahead * ahead[:, 2:].sign()
    bearing = bearing + torch.atan2(ahead[:, 1], ahead[:, 0])
    pos = robot.data.default_root_pose.torch[env_ids, :3] + origin
    pos[:, 0] = center[:, 0] - distance * torch.cos(bearing)
    pos[:, 1] = center[:, 1] - distance * torch.sin(bearing)
    zero = torch.zeros_like(bearing)
    quat = math_utils.quat_from_euler_xyz(zero, zero, bearing + heading)
    if hand_cfg is not None:
        hand = (
            robot.data.body_link_pos_w.torch[env_ids, hand_cfg.body_ids[0]] - robot.data.root_link_pos_w.torch[env_ids]
        )
        pos[:, :2] -= math_utils.quat_apply(quat, hand)[:, :2]
    robot.write_root_pose_to_sim_index(root_pose=torch.cat([pos, quat], dim=1), env_ids=env_ids)
    robot.write_root_velocity_to_sim_index(
        root_velocity=torch.zeros(len(env_ids), 6, device=env.device), env_ids=env_ids
    )


class settled_strategy_chooser(reset_strategy_chooser):
    """Runs the reset strategies, then lets the controller hold still for a while.

    What is left is physically possible: overlaps are pushed out and objects rest on the floor or against the robot.
    The explored strategies first hold random commands, which finds states between those that are easy to describe.
    """

    explore_s, settle_s = 1.5, 2.0

    def __call__(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor, strategies: dict, explored: tuple[str, ...] = ()):
        wbc = env.action_manager.get_term("wbc")
        env.scene.reset(env_ids)
        super().__call__(env, env_ids, strategies)
        wbc.reset(env_ids)
        rows = torch.tensor([name in explored for name in self.names], device=env.device)[self.term_samples]
        random = (2.0 * torch.rand_like(wbc.raw_actions) - 1.0) * rows.unsqueeze(1)
        steps = round(self.explore_s / env.step_dt) * bool(explored)
        for step in range(steps + round(self.settle_s / env.step_dt)):
            wbc.process_actions(random * (step < steps))
            for _ in range(env.cfg.decimation):
                wbc.apply_actions()
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(env.physics_dt)
        if explored:
            # the commands carried the object away from the goal
            robot, thing = env.scene["robot"], env.scene["object"]
            shift = (thing.data.root_pos_w.torch - env.scene.env_origins) * rows.unsqueeze(1)
            shift[:, 2] = 0.0
            for asset in (robot, thing):
                pose = asset.data.root_link_pose_w.torch.clone()
                pose[:, :3] -= shift
                asset.write_root_pose_to_sim_index(root_pose=pose)
        # the actuators and the solver of a robot that blew up would spoil the next state
        env.scene.reset(env_ids)
        clear_solver(env, ~torch.isfinite(env.scene["robot"].data.joint_pos.torch).all(dim=1))


def robot_stands(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Accept states in which the robot is upright on its feet."""
    data = env.scene["robot"].data
    height = data.root_link_pose_w.torch[:, 2] - env.scene.env_origins[:, 2]
    return ((data.projected_gravity_b.torch[:, 2] < -0.95) & (height > 0.4))[env_ids]


def object_rests_unsolved(env: ManagerBasedRLEnv, env_ids: torch.Tensor) -> torch.Tensor:
    """Accept states in which the object rests within reach of the goal and the task is not solved yet."""
    data = env.scene["object"].data
    offset = data.root_pos_w.torch - env.scene.env_origins
    success = env.termination_manager.get_term_cfg("success")
    solved = success.func(env, **{**success.params, "hold_s": 0.0})
    resting = torch.linalg.norm(data.root_lin_vel_w.torch, dim=1) < 0.05
    return (resting & ~solved & (torch.linalg.norm(offset[:, :2], dim=1) < 2.2))[env_ids]


class board_under_rod_chooser(settled_strategy_chooser):
    """Puts the board under the held rod once the robot is settled, because the arm sags by more than the clearance."""

    # height of the tip over the seat and largest distance from the axis of the hole (m)
    places = {
        "inserted": ((0.0, RIM_HEIGHT), 0.0),
        "hover": ((RIM_HEIGHT + 0.001, 0.08), 0.005),
        "far": ((0.05, 0.10), 1.0),
    }

    def __call__(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor, strategies: dict):
        super().__call__(env, env_ids, strategies)
        ranges = torch.tensor([(*self.places[name][0], self.places[name][1]) for name in self.names])
        low, high, radius = ranges.to(env.device)[self.term_samples].unbind(1)
        sample = torch.rand(env.num_envs, 3, device=env.device)
        angle = 2.0 * torch.pi * sample[:, 0]
        # most of the free rods start close to the hole, where a noisy policy finds it first
        sample = torch.where(radius[:, None] > 0.0, sample.square(), sample)
        seat, _ = ROD_16MM.assembled_offset.apply(env.scene["rod"])
        seat[:, 0] += radius * sample[:, 1] * torch.cos(angle)
        seat[:, 1] += radius * sample[:, 1] * torch.sin(angle)
        seat[:, 2] -= low + (high - low) * sample[:, 2]
        pose = NIST_BOARD.assembled_offset.subtract(seat, math_utils.random_yaw_orientation(env.num_envs, env.device))
        env.scene["nistboard"].write_root_pose_to_sim_index(root_pose=torch.cat(pose, dim=1))


class board_follows_rod(ManagerTermBase):
    """Keeps the board where the reset put it under a free rod, while the controller ignores the actions.

    The gripper moves by centimeters while the controller fills its memory, so the policy would never start near the hole.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.offset = torch.zeros(env.num_envs, 3, device=env.device)
        self.free = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def _tip(self) -> torch.Tensor:
        return ROD_16MM.assembled_offset.apply(self._env.scene["rod"])[0]

    def reset(self, env_ids: Sequence[int] | None = None):
        board = self._env.scene["nistboard"]
        seat = NIST_BOARD.assembled_offset.apply(board)[0]
        self.offset[env_ids] = (board.data.root_pos_w.torch - self._tip())[env_ids]
        self.free[env_ids] = (self._tip() - seat)[env_ids, 2] > RIM_HEIGHT

    def __call__(self, env: ManagerBasedRLEnv, env_ids: torch.Tensor, action_name: str):
        warmup_s = env.action_manager.get_term(action_name).cfg.warmup_s
        # up to the state from which the policy acts for the first time
        ids = ((env.episode_length_buf * env.step_dt < warmup_s + 1e-6) & self.free).nonzero().flatten()
        board = env.scene["nistboard"]
        pose = board.data.root_pose_w.torch[ids].clone()
        pose[:, :3] = (self._tip() + self.offset)[ids]
        board.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)


def rod_held_straight(
    env: ManagerBasedRLEnv, env_ids: torch.Tensor, grasp: tuple[float, float, float] = (0.243, 0.0, -0.027)
) -> torch.Tensor:
    """Accept states in which the rod is still in the jaw, at the given position in the wrist frame, and vertical."""
    held = rod_from_wrist(env)
    slip = torch.linalg.norm(held - held.new_tensor(grasp), dim=1)
    return ((slip < 0.015) & (asset_axis_w(env, SceneEntityCfg("rod"), 2)[:, 2] > 0.9995))[env_ids]
