import torch
from typing import Dict, Optional

from embodichain.lab.gym.envs import EmbodiedEnv
from embodichain.lab.gym.utils.registration import register_env


from . import action_bank


@register_env(
    "DrawerOpenPlace",
    max_episode_steps=1400,
    task_program_registration=action_bank.ADAPTER.registration,
    task_program_adapter_factory=action_bank.ADAPTER,
)
class DrawerOpenPlaceEnv(EmbodiedEnv):
    def __init__(self, cfg, **kwargs):
        if cfg.task_program is None:
            cfg.task_program = action_bank.PROGRAM
        super().__init__(cfg=cfg, **kwargs)

        self._success_flag = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )

    def compute_task_state(self, **kwargs):
        duck = self.sim.get_rigid_object("duck")
        drawer = self.sim.get_articulation("drawer")

        duck_final_xpos = duck.get_local_pose(to_matrix=True)
        drawer_pose = drawer.get_link_pose("outer_box", to_matrix=True)

        duck_pos_xy = duck_final_xpos[:, :2, 3]
        drawer_pos_xy = drawer_pose[:, :2, 3]

        # Success requires the duck to stay near the drawer in XY plane.
        duck_drawer_dist = torch.linalg.norm(duck_pos_xy - drawer_pos_xy, dim=-1)
        print(f"Duck-Drawer distance: {duck_drawer_dist.item():.4f}")
        dist_threshold = 0.1
        self._success_flag = duck_drawer_dist <= dist_threshold

        metrics = {
            "duck_drawer_dist": duck_drawer_dist,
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
