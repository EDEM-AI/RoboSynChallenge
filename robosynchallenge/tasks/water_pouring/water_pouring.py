# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

import torch
from typing import Dict, Optional, Tuple

from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.utils.registration import register_env

from . import action_bank


@register_env(
    "WaterPouring",
    max_episode_steps=1500,
    task_program_registration=action_bank.POUR_ADAPTER.registration,
    task_program_adapter_factory=action_bank.POUR_ADAPTER,
)
class WaterPouringEnv(EmbodiedEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = action_bank.POUR_PROGRAM
        super().__init__(cfg=cfg, **kwargs)

        self._success_flag = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._reset_pouring_state()

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset environment and pouring state flags."""
        obs, info = super().reset(seed=seed, options=options)
        self._reset_pouring_state()

        if options is None:
            options = {}
        reset_ids = options.get(
            "reset_ids",
            torch.arange(self.num_envs, dtype=torch.int32, device=self.device),
        )
        self._success_flag[reset_ids] = False

        return obs, info

    def _reset_pouring_state(self) -> None:
        bottle_pose = self.sim.get_rigid_object("bottle").get_local_pose(to_matrix=True)
        self._initial_bottle_z = bottle_pose[:, 2, 3].clone()
        self._grasp_started = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._grasp_lost = torch.zeros_like(self._grasp_started)
        self._pouring_started = torch.zeros_like(self._grasp_started)

    def _evaluate_task_state(self) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        bottle_pose = self.sim.get_rigid_object("bottle").get_local_pose(to_matrix=True)
        cup_pose = self.sim.get_rigid_object("cup").get_local_pose(to_matrix=True)
        right_eef_pose = self.robot.get_link_pose("right_link6", to_matrix=True)

        bottle_axis = bottle_pose[:, :3, 1]
        bottle_position = bottle_pose[:, :3, 3]
        cup_position = cup_pose[:, :3, 3]
        bottle_angle = torch.acos(bottle_axis[:, 2].clamp(-1.0, 1.0))
        bottle_mouth = bottle_position + 0.236 * bottle_axis
        mouth_to_cup = cup_position - bottle_mouth

        near_gripper = (
            torch.linalg.norm(bottle_position - right_eef_pose[:, :3, 3], dim=-1) < 0.30
        )
        held = near_gripper & (
            (bottle_position[:, 2] > self._initial_bottle_z + 0.03) | self._grasp_started
        )
        relative_pose_valid = (
            (torch.linalg.norm(mouth_to_cup[:, :2], dim=-1) < 0.08)
            & (bottle_mouth[:, 2] > cup_position[:, 2] + 0.04)
            & (bottle_mouth[:, 2] < cup_position[:, 2] + 0.30)
            & (torch.sum(bottle_axis[:, :2] * mouth_to_cup[:, :2], dim=-1) > -0.02)
        )
        cup_fall = self._is_fall_z(cup_pose)
        pouring_now = (
            held
            & (bottle_angle > torch.pi / 4)
            & (bottle_angle < 2 * torch.pi / 3)
            & relative_pose_valid
            & (~cup_fall)
        )
        self._grasp_started |= held
        self._grasp_lost |= self._grasp_started & (~held)
        self._pouring_started |= pouring_now
        returned_upright = held & (bottle_angle < torch.pi / 4)
        success = (
            self._pouring_started
            & returned_upright
            & (~self._grasp_lost)
            & (~cup_fall)
        )
        metrics = {
            "bottle_angle": bottle_angle,
            "pouring_now": pouring_now,
            "grasp_started": self._grasp_started,
            "grasp_lost": self._grasp_lost,
            "returned_upright": returned_upright,
            "cup_fall": cup_fall,
        }
        return success, cup_fall, metrics

    def compute_task_state(self, **kwargs):
        success, cup_fall, metrics = self._evaluate_task_state()

        self._success_flag |= success

        fail = torch.zeros_like(self._success_flag, dtype=torch.bool)
        success = torch.zeros_like(fail, dtype=torch.bool)
        return success, fail, metrics

    def is_task_success(self, **kwargs) -> torch.Tensor:
        return self._success_flag

    def _is_fall_y(self, pose: torch.Tensor) -> torch.Tensor:
        # Extract z-axis from rotation matrix (last column, first 3 elements)
        pose_rz = pose[:, :3, 1]
        world_z_axis = torch.tensor([0, 0, 1], dtype=pose.dtype, device=pose.device)

        # Compute dot product for each batch element
        dot_product = torch.sum(pose_rz * world_z_axis, dim=-1)  # Shape: (batch_size,)

        # Clamp to avoid numerical issues with arccos
        dot_product = torch.clamp(dot_product, -1.0, 1.0)

        # Compute angle and check if fallen
        angle = torch.arccos(dot_product)
        return angle >= torch.pi / 4

    def _is_fall_z(self, pose: torch.Tensor) -> torch.Tensor:
        # Extract z-axis from rotation matrix (last column, first 3 elements)
        pose_rz = pose[:, :3, 2]
        world_z_axis = torch.tensor([0, 0, 1], dtype=pose.dtype, device=pose.device)

        # Compute dot product for each batch element
        dot_product = torch.sum(pose_rz * world_z_axis, dim=-1)  # Shape: (batch_size,)

        # Clamp to avoid numerical issues with arccos
        dot_product = torch.clamp(dot_product, -1.0, 1.0)

        # Compute angle and check if fallen
        angle = torch.arccos(dot_product)
        return angle >= torch.pi / 4
