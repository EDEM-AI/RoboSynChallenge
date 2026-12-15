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
    "ItemsHandover",
    max_episode_steps=1500,
    task_program_registration=action_bank.ADAPTER.registration,
    task_program_adapter_factory=action_bank.ADAPTER,
)
class ItemsHandoverEnv(EmbodiedEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = action_bank.PROGRAM
        super().__init__(cfg=cfg, **kwargs)

        self._success_flag = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def _evaluate_task_state(self) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        pen = self.sim.get_rigid_object("pen")
        holder = self.sim.get_rigid_object("holder")

        pen_final_xpos = pen.get_local_pose(to_matrix=True)
        holder_final_xpos = holder.get_local_pose(to_matrix=True)

        pen_ret = self._is_fall_x(pen_final_xpos)
        holder_ret = self._is_fall_y(holder_final_xpos)
        pen_pos_xy = pen_final_xpos[:, :2, 3]
        holder_pos_xy = holder_final_xpos[:, :2, 3]

        dist = torch.linalg.norm(pen_pos_xy - holder_pos_xy, dim=-1)
        # print(f"Pen-Holder distance: {dist.item():.4f}")
        dist_threshold = 0.03
        pen_near_holder = dist <= dist_threshold

        success = (~holder_ret) & pen_near_holder & (~pen_ret)
        metrics = {
            "pen_holder_dist": dist,
            "holder_fall": holder_ret,
            "pen_fall": pen_ret,
        }
        return success, holder_ret, metrics

    def _get_pen_holder_overlap_ok(self):
        pen = self.sim.get_rigid_object("pen")
        holder = self.sim.get_rigid_object("holder")

        pen_aabb = None
        holder_aabb = None
        try:
            pen_aabb = pen._entities[0].get_aabb_attr()
        except Exception:
            try:
                pen_aabb = pen.get_aabb_attr()
            except Exception:
                pen_aabb = None

        try:
            holder_aabb = holder._entities[0].get_aabb_attr()
        except Exception:
            try:
                holder_aabb = holder.get_aabb_attr()
            except Exception:
                holder_aabb = None

        if pen_aabb is None or holder_aabb is None:
            return None

        # AABB format: [minx,miny,minz,maxx,maxy,maxz]
        pen_min_z, pen_max_z = float(pen_aabb[2]), float(pen_aabb[5])
        holder_min_z, holder_max_z = float(holder_aabb[2]), float(holder_aabb[5])
        overlap = min(pen_max_z, holder_max_z) - max(pen_min_z, holder_min_z)
        return torch.full(
            (self.num_envs,),
            bool(overlap > 0.08),
            dtype=torch.bool,
            device=self.device,
        )

    def compute_task_state(self, **kwargs):
        success, holder_ret, metrics = self._evaluate_task_state()

        overlap_ok = self._get_pen_holder_overlap_ok()
        if overlap_ok is not None:
            success = success & overlap_ok
            metrics["pen_holder_z_overlap_ok"] = overlap_ok

        self._success_flag = success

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

        return obs, info

    def _is_fall_x(self, pose: torch.Tensor) -> torch.Tensor:
        # Extract x-axis from rotation matrix (last column, first 3 elements)
        pose_rz = pose[:, :3, 0]
        world_z_axis = torch.tensor([0, 0, 1], dtype=pose.dtype, device=pose.device)

        # Compute dot product for each batch element
        dot_product = torch.sum(pose_rz * world_z_axis, dim=-1)  # Shape: (batch_size,)

        # Clamp to avoid numerical issues with arccos
        dot_product = torch.clamp(dot_product, -1.0, 1.0)

        # Compute angle and check if fallen
        angle = torch.arccos(dot_product)
        return angle >= 1.309

    def _is_fall_y(self, pose: torch.Tensor) -> torch.Tensor:
        # Extract x-axis from rotation matrix (last column, first 3 elements)
        pose_rz = pose[:, :3, 1]
        world_z_axis = torch.tensor([0, 0, 1], dtype=pose.dtype, device=pose.device)

        # Compute dot product for each batch element
        dot_product = torch.sum(pose_rz * world_z_axis, dim=-1)  # Shape: (batch_size,)

        # Clamp to avoid numerical issues with arccos
        dot_product = torch.clamp(dot_product, -1.0, 1.0)

        # Compute angle and check if fallen
        angle = torch.arccos(dot_product)
        return angle >= 1.309
