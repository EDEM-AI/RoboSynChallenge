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
    "ClickBell",
    max_episode_steps=361,
    task_program_registration=action_bank.ADAPTER.registration,
    task_program_adapter_factory=action_bank.ADAPTER,
)
class ClickBellEnv(EmbodiedEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = action_bank.PROGRAM
        super().__init__(cfg=cfg, **kwargs)

        self._success_flag = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def compute_task_state(self, **kwargs):
        button = self.sim.get_articulation("button")
        button_qpos = button.get_qpos()

        # button.urdf uses a single prismatic joint with range [-0.005, 0.0].
        # Treat any detectable displacement as success (with tiny epsilon to avoid numerical noise).
        press_depth = -button_qpos[:, 0]
        movement_threshold = 0.0048
        current_success = press_depth >= movement_threshold

        # 粘滞锁存：回合内任意一步按到位即记为成功
        self._success_flag |= current_success

        metrics = {
            "press_depth": press_depth,
            "movement_threshold": movement_threshold,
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

        return obs, info
