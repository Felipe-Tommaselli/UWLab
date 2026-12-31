# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import SceneEntityCfg

from uwlab_tasks.manager_based.manipulation.newton_safety import clear_solver
from uwlab_tasks.manager_based.manipulation.nist.mdp.events import reset_strategy_chooser

from .observations import asset_axis_w

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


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
