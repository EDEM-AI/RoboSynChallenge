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

import math

import torch

from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.utils.registration import register_env

from embodichain.lab.sim.cfg import RigidConstraintCfg

from . import action_bank


@register_env(
    "ItemAssembly",
    max_episode_steps=1500,
    task_program_registration=action_bank.ADAPTER.registration,
    task_program_adapter_factory=action_bank.ADAPTER,
)
class ItemAssemblyEnv(EmbodiedEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = action_bank.PROGRAM
        super().__init__(cfg=cfg, **kwargs)

        self._sleeve = self.sim.get_rigid_object("guijiao1")
        self._insert = self.sim.get_rigid_object("guijiao2")
        self._contact_sensor = self.sim.get_sensor("guijiao_contact")
        self._sleeve_id = self._contact_sensor.get_actor_ids("guijiao1")
        self._insert_id = self._contact_sensor.get_actor_ids("guijiao2")

        self._guijiao_attached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._success_flag = torch.zeros_like(self._guijiao_attached)

    def _docking_metrics(self):
        sleeve = self._sleeve.get_local_pose(to_matrix=True)
        insert = self._insert.get_local_pose(to_matrix=True)
        valid = torch.isfinite(sleeve).all(dim=(1, 2)) & torch.isfinite(insert).all(dim=(1, 2))
        sleeve_axis = sleeve[:, :3, 0]
        alignment = (sleeve_axis * insert[:, :3, 0]).sum(dim=-1).abs().clamp_max(1)
        angle = torch.acos(alignment)
        sleeve_axis = sleeve_axis / sleeve_axis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        delta = insert[:, :3, 3] - sleeve[:, :3, 3]
        along_axis = (delta * sleeve_axis).sum(dim=-1, keepdim=True) * sleeve_axis
        lateral = torch.linalg.vector_norm(delta - along_axis, dim=-1)

        minimum = action_bank.tube_contact_distance(
            self._contact_sensor, self._sleeve_id, self._insert_id
        )
        return angle, lateral, minimum, valid

    def compute_task_state(self, **kwargs):
        angle, lateral, separation, valid = self._docking_metrics()
        aligned = angle <= math.radians(15)
        contact = separation <= 0.003
        lateral_tol = kwargs.get("lateral_tol")
        if lateral_tol is None:
            lateral_tol = getattr(self, "success_lateral_tol", 0.02)
        lateral_ok = lateral <= lateral_tol
        self._success_flag = (
            valid & aligned & contact & lateral_ok
            & (self.elapsed_steps >= getattr(self, "success_min_steps", 5))
        )
        keep_running = torch.zeros_like(self._success_flag)
        metrics = {
            "guijiao_angle_deg": torch.rad2deg(angle),
            "guijiao_lateral_offset": lateral,
            "guijiao_angle_ok": aligned,
            "guijiao_lateral_ok": lateral_ok,
            "guijiao_min_contact_dist": separation,
            "guijiao_contact_ok": contact,
        }
        return keep_running, keep_running, metrics

    def step(self, action, **kwargs):
        result = super().step(action, **kwargs)
        # The contact sensor owns physics actor IDs, which differ from render IDs.
        angle, _, separation, valid = self._docking_metrics()
        attach = (
            valid & (angle <= math.radians(15)) & (separation <= 0.003)
            & ~self._guijiao_attached
        )
        if attach.any():
            self.sim.create_rigid_constraint(
                cfg=RigidConstraintCfg(
                    name="guijiao_weld",
                    rigid_object_a_uid="guijiao1",
                    rigid_object_b_uid="guijiao2",
                    local_frame_a=None,
                    local_frame_b=None,
                ),
                env_ids=attach.nonzero().flatten(),
            )
            self._guijiao_attached |= attach
        return result

    def is_task_success(self, **kwargs):
        return self._success_flag

    def reset(self, seed=None, options=None):
        ids = (options or {}).get("reset_ids", torch.arange(self.num_envs, device=self.device))
        if self._guijiao_attached[ids].any():
            self.sim.remove_rigid_constraint("guijiao_weld", env_ids=ids)
        self._guijiao_attached[ids] = False
        obs, info = super().reset(seed=seed, options=options)
        self._success_flag[ids] = False
        return obs, info
