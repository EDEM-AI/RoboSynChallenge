# ----------------------------------------------------------------------------
# Copyright (c) 2021-2025 DexForce Technology Co., Ltd.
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

"""Run a challenge task with EmbodiChain's native collector and replay CLI."""

import argparse
import os
from pathlib import Path


def configure_runtime():
    root = Path(__file__).resolve().parents[1]
    os.environ.setdefault("EMBODICHAIN_DATA_ROOT", str(root / "assets"))
    if not (os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")):
        os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
        os.environ.setdefault("SDL_VIDEO_DRIVER", "offscreen")


def launcher_parser():
    configure_runtime()
    from embodichain.lab.gym.utils import gym_utils
    from embodichain.lab.gym.utils.registration import discover_task_packages, execute_init_hooks

    discover_task_packages()
    execute_init_hooks()
    parser = argparse.ArgumentParser()
    gym_utils.add_env_launcher_args_to_parser(parser, require_gym_config=True)
    return parser


def build_config(path, options):
    """Build the SDK environment configuration for policy evaluation."""
    parser = launcher_parser()
    from embodichain.lab.gym.utils import gym_utils

    args = parser.parse_args(["--gym_config", str(path)])
    for key in ("device", "seed", "headless", "renderer", "arena_space", "gpu_id", "num_envs"):
        if options.get(key) is not None:
            setattr(args, key, options[key])
    args.num_envs = args.num_envs or 1
    if options.get("enable_rt"):
        args.renderer = "rt"
    args.filter_visual_rand = options.get("filter_visual_rand", False)
    args.filter_dataset_saving = True

    cfg, config, _ = gym_utils.build_env_cfg_from_args(args)
    return cfg, config


def probe_expert(env):
    """Return the plan length, or None when the Task Program stops early."""
    from embodichain.lab.gym.envs.demo import execute_demo_episode

    # Segments are planned lazily. Intermediate failures prevent further
    # planning, but a verdict after the last action is not a seed filter.
    demo = execute_demo_episode(env)
    if not demo.length and demo.terminal_reason in ("empty_plan", "empty_segment"):
        return 0
    if not demo.segments:
        return None
    last = demo.segments[-1]
    if len(demo.segments) != last.metadata.get("segment_count") or last.end_step == last.start_step:
        return None
    if last.outcome_kind not in ("succeeded", "validation_failed", "post_policy_failed"):
        return None
    return demo.length


def collect(env, target, *, recording, debug_mode=False):
    """Retry rejected batches until the requested number of episodes is saved."""
    from embodichain.lab.scripts.run_task import generate_function

    env.reset(options={"save_data": False})
    if not recording:
        # Exercise exactly the requested number of attempts, including rejects.
        rejected = 0
        for index in range(target):
            if not generate_function(
                env, time_id=index, max_attempts=1,
                reset_before=False, debug_mode=debug_mode,
            ):
                rejected += 1
        if rejected:
            raise RuntimeError(f"Expert rejected {rejected}/{target} generation attempts")
        return

    saved = 0
    while saved < target:
        count = min(env.unwrapped.num_envs, target - saved)
        # The SDK resets on both commit and rejection. Only retry a rejection.
        if generate_function(
            env, time_id=saved, save_env_ids=tuple(range(count)),
            max_attempts=1, reset_before=False, debug_mode=debug_mode,
        ):
            saved += count
            print(f"Saved successful episodes: {saved}/{target}", flush=True)


def run_replay(argv):
    """Keep native replay on the SDK CLI, including fluid sidecar handling."""
    import torch
    from embodichain.lab.scripts import run_task

    parser = run_task._create_parser()
    args = parser.parse_args(argv)
    if not args.replay_trajectory or args.preview or args.record_fluid_state:
        return run_task.cli(argv)

    # As in the SDK, replay files must come from a trusted source.
    data = torch.load(args.replay_trajectory, map_location="cpu", weights_only=False)
    if not isinstance(data, dict) or "states" in data or not {"state", "action"} <= data.keys():
        del data
        return run_task.cli(argv)

    import gymnasium as gym
    from embodichain.lab.gym.utils import gym_utils
    from embodichain.lab.gym.utils.registration import discover_task_packages, execute_init_hooks
    from embodichain.lab.sim import SimulationManager
    from robosynchallenge.replay import replay_trajectory

    discover_task_packages()
    execute_init_hooks()
    args.filter_dataset_saving = True
    cfg, config, action_config = gym_utils.build_env_cfg_from_args(args)
    if cfg.num_envs != 1:
        parser.error("Legacy replay requires --num_envs 1")
    env = gym.make(id=config["id"], cfg=cfg, **action_config)
    try:
        replay_trajectory(env, data, mode=args.replay_mode)
    finally:
        env.unwrapped.close(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def main():
    configure_runtime()
    # Preserve the challenge action configuration binding.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--action_config", "--action-config", type=Path)
    parser.add_argument("--gym_config", "--gym-config", type=Path)
    args, other = parser.parse_known_args()
    if args.gym_config:
        binding = args.gym_config.resolve().parents[1] / "action_config.json"
        if args.action_config and args.action_config.resolve() != binding:
            parser.error(f"Expected the registered action configuration {binding}")
        other = ["--gym_config", str(args.gym_config), *other]

    from embodichain.lab.scripts.run_task import cli, resolve_collection_plan

    if "--replay" in other:
        return run_replay(other)
    if any(flag in other for flag in ("--help", "-h", "--preview")):
        return cli(other)

    parser = launcher_parser()
    parser.add_argument("--dataset-dir", dest="expansion_dataset_dir")
    parser.add_argument("--debug-mode", action="store_true")
    args, unknown = parser.parse_known_args(other)
    if unknown:
        return cli(other)

    import gymnasium as gym
    from embodichain.lab.gym.utils.gym_utils import build_env_cfg_from_args
    from embodichain.lab.sim import SimulationManager

    cfg, config, _ = build_env_cfg_from_args(args)
    plan = resolve_collection_plan(args, config)
    env = gym.make(id=config["id"], cfg=cfg)
    try:
        recording = not args.filter_dataset_saving and bool(config["env"].get("dataset"))
        collect(env, plan.target_episodes, recording=recording, debug_mode=args.debug_mode)
    finally:
        env.unwrapped.close(exit_process=False)
        SimulationManager.flush_cleanup_queue()


if __name__ == "__main__":
    main()
