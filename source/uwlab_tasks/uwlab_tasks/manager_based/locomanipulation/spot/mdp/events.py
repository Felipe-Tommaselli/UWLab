# Copyright (c) 2024-2026, The UW Lab Project Developers. (https://github.com/uw-lab/UWLab/blob/main/CONTRIBUTORS.md).
# All Rights Reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils
from isaaclab.managers import EventTermCfg, SceneEntityCfg

from uwlab_tasks.manager_based.manipulation.nist.mdp.events import reset_accumulator
from uwlab_tasks.manager_based.manipulation.nist.utils.state_ops import get_reset_state

from .observations import rod_tip_w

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


def place_socket_near_rod(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    radius_range: tuple[float, float],
    height_range: tuple[float, float],
    rod_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="arm0_link_wr1"),
    socket_cfg: SceneEntityCfg = SceneEntityCfg("socket"),
):
    """Place the socket so that the tip of the held rod is at the given height and radius from the hole."""
    tip = rod_tip_w(env, rod_cfg)[env_ids]
    sample = torch.rand_like(tip)
    radius = torch.lerp(*torch.tensor(radius_range, device=env.device), sample[:, 0])
    height = torch.lerp(*torch.tensor(height_range, device=env.device), sample[:, 1])
    angle = 2.0 * math.pi * sample[:, 2]
    offset = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle), -height], dim=1)
    yaw = math_utils.random_yaw_orientation(len(tip), env.device)
    env.scene[socket_cfg.name].write_root_pose_to_sim_index(
        root_pose=torch.cat([tip + offset, yaw], dim=1), env_ids=env_ids
    )


class settled_reset_accumulator(reset_accumulator):
    """Bank of states in which a whole-body controller holds the robot still, sampled by success rate.

    The controller settles the robot in random gripper poses and the strategies then place the objects around it, so
    every state is balanced and reachable. The memory of the controller is part of the state: a robot restored without
    it swings the gripper by centimeters.
    """

    def _precollect(self, env: ManagerBasedRLEnv, reset_term: EventTermCfg):
        params = self.cfg.params
        wbc = env.action_manager.get_term("wbc")
        robot = env.scene["robot"]
        env_ids = torch.arange(env.num_envs, device=env.device)
        self.memory = torch.zeros(self.buffer_size, wbc.memory().shape[1], device=env.device)
        self.buffer.set_tag_names(self.names)
        while not self.buffer.is_full:
            for term in params["settle_terms"]:
                term.func(env, env_ids, **term.params)
            wbc.reset()
            goal = torch.rand_like(wbc.ee_goal)
            wbc.ee_goal[:] = torch.lerp(*torch.tensor(params["ee_goal_box"], device=env.device), goal)
            level = torch.rand(env.num_envs, device=env.device) < params["level_fraction"]
            turn = torch.lerp(*torch.tensor(params["ee_euler_range"], device=env.device), torch.rand_like(goal))
            down = math_utils.quat_from_euler_xyz(*turn.unbind(dim=1))
            wbc.ee_goal_quat[:] = torch.where(level[:, None], wbc.ee_goal_quat, down)
            for _ in range(round(params["settle_time_s"] / env.step_dt)):
                wbc.process_actions(torch.zeros_like(wbc.raw_actions))
                for _ in range(env.cfg.decimation):
                    wbc.apply_actions()
                    env.scene.write_data_to_sim()
                    env.sim.step(render=False)
                    env.scene.update(env.physics_dt)
            error = torch.linalg.norm(wbc.ee_goal - wbc.ee_pos, dim=1)
            error += torch.linalg.norm(math_utils.quat_box_minus(wbc.ee_goal_quat, wbc.ee_quat), dim=1)
            settled = (error < 0.2) & (robot.data.projected_gravity_b.torch[:, 2] < -0.98)
            for _ in range(params["placements"]):
                reset_term.func(env, env_ids, **reset_term.params)
                socket = env.scene["socket"].data.root_pos_w.torch
                height = socket[:, 2] - env.scene.env_origins[:, 2]
                away = wbc.to_task_frame(socket)[:, :2].abs() > torch.tensor(params["clearance"], device=env.device)
                far = torch.tensor([name == "far" for name in self.names], device=env.device)
                far = far[reset_term.func.term_samples]
                low, high = params["socket_height_range"]
                valid = settled & away.any(dim=1) & (height > low) & (height < high) & (far | ~level)
                ids = env_ids[valid]
                start, count = self.buffer.add(get_reset_state(env, ids, self.reset_assets, is_relative=True))
                slots = torch.arange(start, start + count, device=env.device)
                self.buffer.set_tags(slots, reset_term.func.term_samples[ids[:count]])
                self.memory[slots] = wbc.memory()[ids[:count]]
                if self.buffer.is_full:
                    break
        self.precollecting_phase = False

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        reset_term: EventTermCfg,
        settle_terms: list[EventTermCfg],
        reset_assets: list[str],
        buffer_size: int,
        ee_goal_box: tuple[tuple[float, float, float], tuple[float, float, float]],
        ee_euler_range: tuple[tuple[float, float, float], tuple[float, float, float]],
        level_fraction: float,
        settle_time_s: float,
        placements: int,
        clearance: tuple[float, float],
        socket_height_range: tuple[float, float],
        sgs: bool = True,
    ):
        """Restore a sampled state.

        Args:
            env: The environment.
            env_ids: Environments to reset.
            reset_term: Draws a strategy per environment, which places the objects around the settled robot.
            settle_terms: Events that put the robot in its initial state before the controller settles it.
            reset_assets: Names of the assets stored in the bank.
            buffer_size: Number of states in the bank.
            ee_goal_box: Lower and upper corner of the gripper goals (m), in the task frame.
            ee_euler_range: Lower and upper roll, pitch and yaw of the gripper goals (rad).
            level_fraction: Share of robots that keep the gripper level. Only the "far" strategy uses them.
            settle_time_s: Time for the controller to reach its goal.
            placements: Number of object placements tried per settled robot.
            clearance: Objects stay out of this distance (m) ahead and sideways of the base.
            socket_height_range: Accepted heights (m) of the socket above the floor.
            sgs: Whether to sample states by success rate instead of uniformly.
        """
        wbc = env.action_manager.get_term("wbc")
        super().__call__(env, env_ids, reset_term, reset_assets, sgs=sgs)
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        if wbc.restored_memory is None:
            wbc.restored_memory = torch.zeros(env.num_envs, self.memory.shape[1], device=env.device)
        wbc.restored_memory[env_ids] = self.memory[self.sampled_slots[env_ids]]
