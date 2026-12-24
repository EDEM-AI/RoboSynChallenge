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
    "TableRearrangement",
    max_episode_steps=1400,
    task_program_registration=action_bank.ADAPTER.registration,
    task_program_adapter_factory=action_bank.ADAPTER,
)
class TableRearrangementEnv(EmbodiedEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = action_bank.PROGRAM
        super().__init__(cfg=cfg, **kwargs)

        self._success_flag = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def compute_task_state(self, **kwargs):
        fork = self.sim.get_rigid_object("fork")
        spoon = self.sim.get_rigid_object("spoon")
        plate = self.sim.get_rigid_object("plate")
        plate_pose = plate.get_local_pose(to_matrix=True)

        # Compute target positions from plate pose
        spoon_place_target_y = plate_pose[:, 1, 3] - 0.16
        fork_place_target_y = plate_pose[:, 1, 3] + 0.16

        spoon_pose = spoon.get_local_pose(to_matrix=True)
        spoon_y = spoon_pose[:, 1, 3]
        spoon_z = spoon_pose[:, 2, 3]

        fork_pose = fork.get_local_pose(to_matrix=True)
        fork_y = fork_pose[:, 1, 3]
        fork_z = fork_pose[:, 2, 3]

        plate_z = plate_pose[:, 2, 3]

        tolerance = self.metadata.get("success_params", {}).get("tolerance", 0.02)
        height_tolerance = self.metadata.get("success_params", {}).get(
            "height_tolerance", 0.05
        )

        # spoon and fork should be placed near the target y position and not be floating too high above the plate.
        y_ok = (
            (torch.abs(spoon_y - spoon_place_target_y) <= tolerance)
            & (torch.abs(fork_y - fork_place_target_y) <= tolerance)
        )
        z_ok = (
            ((spoon_z - plate_z) <= height_tolerance)
            & ((fork_z - plate_z) <= height_tolerance)
        )

        current_success = y_ok & z_ok

        self._success_flag = current_success

        metrics = {
            "spoon_y_err": torch.abs(spoon_y - spoon_place_target_y),
            "fork_y_err": torch.abs(fork_y - fork_place_target_y),
            "spoon_z_above_plate": spoon_z - plate_z,
            "fork_z_above_plate": fork_z - plate_z,
        }
        fail = torch.zeros_like(self._success_flag, dtype=torch.bool)
        success = torch.zeros_like(fail, dtype=torch.bool)
        return success, fail, metrics

    def is_task_success(self, *args, **kwargs) -> torch.Tensor:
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
