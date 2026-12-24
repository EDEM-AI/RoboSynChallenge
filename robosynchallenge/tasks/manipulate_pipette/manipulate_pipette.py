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
from typing import Dict, Optional

from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.utils.registration import register_env

from . import action_bank


@register_env(
    "ManipulatePipette",
    max_episode_steps=1500,
    task_program_registration=action_bank.ADAPTER.registration,
    task_program_adapter_factory=action_bank.ADAPTER,
)
class ManipulatePipetteEnv(EmbodiedEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = action_bank.PROGRAM
        super().__init__(cfg=cfg, **kwargs)

        self._pipette_min_reach_count = torch.zeros(
            self.num_envs, dtype=torch.int32, device=self.device
        )
        self._pipette_was_at_min = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._pipette_min_tolerance = 1e-4

        self._success_flag = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def compute_task_state(self, **kwargs):
        success, _ = self._evaluate_task_state()

        self._success_flag = success

        metrics = {
            "pipette_min_reach_count": self._pipette_min_reach_count,
            "pipette_was_at_min": self._pipette_was_at_min,
        }
        fail = torch.zeros_like(self._success_flag, dtype=torch.bool)
        success = torch.zeros_like(fail, dtype=torch.bool)
        return success, fail, metrics

    def is_task_success(self, **kwargs) -> torch.Tensor:
        return self._success_flag

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        obs, info = super().reset(seed=seed, options=options)

        if options is None:
            options = {}
        reset_ids = options.get(
            "reset_ids",
            torch.arange(self.num_envs, dtype=torch.int32, device=self.device),
        )
        self._success_flag[reset_ids] = False
        self._pipette_min_reach_count[reset_ids] = 0
        self._pipette_was_at_min[reset_ids] = False
        return obs, info

    def _evaluate_task_state(self):
        beaker1 = self.sim.get_rigid_object("beaker1")
        pipette = self.sim.get_articulation("pipette")

        beaker1_fall = self._is_fall_z(beaker1.get_local_pose(to_matrix=True))
        pipette_fall = self._is_fall_x(pipette.get_local_pose(to_matrix=True))
        failed = beaker1_fall | pipette_fall

        slide_qpos = pipette.get_qpos()[:, 0]
        slide_min = self._get_pipette_slide_min(pipette)
        at_min = slide_qpos <= 0.66 * slide_min + self._pipette_min_tolerance
        newly_reached_min = at_min & ~self._pipette_was_at_min

        self._pipette_min_reach_count += newly_reached_min.to(torch.int32)
        self._pipette_was_at_min = at_min

        # print(
        #     "[ManipulatePipette] pipette sliding joint \n"
        #     f"qpos={slide_qpos.detach().cpu().tolist()}, \n"
        #     f"min={slide_min.detach().cpu().tolist()}, \n"
        #     f"at_min={at_min.detach().cpu().tolist()}, \n"
        #     f"min_reach_count={self._pipette_min_reach_count.detach().cpu().tolist()}"
        # )

        pipette_pressed_twice = self._pipette_min_reach_count >= 1
        success = (~failed) & pipette_pressed_twice
        return success, beaker1_fall

    def _is_fall_z(self, pose: torch.Tensor) -> torch.Tensor:
        pose_rz = pose[:, :3, 2]
        world_z_axis = torch.tensor([0, 0, 1], dtype=pose.dtype, device=pose.device)
        dot_product = torch.sum(pose_rz * world_z_axis, dim=-1)
        dot_product = torch.clamp(dot_product, -1.0, 1.0)
        angle = torch.arccos(dot_product)
        return angle >= torch.pi / 9

    def _is_fall_x(self, pose: torch.Tensor) -> torch.Tensor:
        pose_rz = pose[:, :3, 0]
        world_z_axis = torch.tensor([0, 0, 1], dtype=pose.dtype, device=pose.device)
        dot_product = torch.sum(pose_rz * world_z_axis, dim=-1)
        dot_product = torch.clamp(dot_product, -1.0, 1.0)
        angle = torch.arccos(dot_product)
        return angle >= torch.pi / 9

    def _get_pipette_slide_min(self, pipette) -> torch.Tensor:
        try:
            limits = pipette.qpos_limits
        except AttributeError:
            limits = None

        if limits is None and hasattr(pipette, "body_data"):
            limits = pipette.body_data.qpos_limits

        if limits is None:
            limits = torch.as_tensor(
                [entity.get_joint_limits() for entity in pipette.entities],
                dtype=torch.float32,
                device=self.device,
            )

        limits = limits.to(device=self.device, dtype=torch.float32)
        return limits[:, 0, 0]
