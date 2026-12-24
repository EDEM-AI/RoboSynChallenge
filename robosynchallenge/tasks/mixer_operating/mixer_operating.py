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

from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.utils.registration import register_env


from . import action_bank


@register_env(
    "MixerOperating",
    max_episode_steps=1500,
    task_program_registration=action_bank.ADAPTER.registration,
    task_program_adapter_factory=action_bank.ADAPTER,
)
class MixerOperatingEnv(EmbodiedEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = action_bank.PROGRAM
        super().__init__(cfg=cfg, **kwargs)
        self._pressed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._success_flag = torch.zeros_like(self._pressed)
        self._contact_sensor = self.sim.get_sensor("beaker_mixer_button_contact")
        self._mixer_ids = self._contact_sensor.get_actor_ids("beaker_mixer")
        self._finger_ids = self._contact_sensor.get_actor_ids(
            self.robot.uid, ("left_link7", "left_link8")
        )

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        ids = (options or {}).get("reset_ids")
        if ids is None:
            self._pressed.zero_()
            self._success_flag.zero_()
        else:
            self._pressed[ids] = False
            self._success_flag[ids] = False
        return obs, info

    def _placement(self):
        mixer = self.sim.get_rigid_object("beaker_mixer").get_local_pose(to_matrix=True)
        beaker = self.sim.get_rigid_object("beaker").get_local_pose(to_matrix=True)
        distance = torch.linalg.vector_norm(beaker[:, :2, 3] - mixer[:, :2, 3], dim=-1)
        upright = beaker[:, 2, 2] > 0.5
        return mixer, distance, upright

    def compute_task_state(self, **kwargs):
        mixer, distance, upright = self._placement()
        contact = self._contact_sensor.get_data()
        point = mixer[:, :3, :3] @ mixer.new_tensor(action_bank.SWITCH_POSITION) + mixer[:, :3, 3]
        a, b = contact["user_ids"].unbind(dim=-1)
        a_is_finger = (a[:, :, None] == self._finger_ids[:, None, :]).any(dim=-1)
        b_is_finger = (b[:, :, None] == self._finger_ids[:, None, :]).any(dim=-1)
        actors = ((a == self._mixer_ids) & b_is_finger) | (
            (b == self._mixer_ids) & a_is_finger
        )
        near_switch = (
            torch.linalg.vector_norm(contact["position"] - point[:, None], dim=-1)
            <= 0.01
        )
        self._pressed |= (
            contact["is_valid"]
            & contact["impulse_valid"]
            & actors
            & near_switch
            & (contact["impulse"] >= 0.01)
        ).any(dim=1)
        self._success_flag = upright & (distance <= 0.08) & self._pressed
        keep_running = torch.zeros_like(self._pressed)
        return (
            keep_running,
            keep_running,
            {
                "beaker_mixer_dist": distance,
                "beaker_fall": ~upright,
                "button_contact_happened": self._pressed,
            },
        )

    def is_task_success(self, **kwargs):
        return self._success_flag
