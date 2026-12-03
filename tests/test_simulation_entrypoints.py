"""CPU regressions for policy evaluation and recorded replay entry points."""

import json
import os
import re
import subprocess
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from embodichain.lab.gym.envs import demo
from embodichain.lab.gym.utils import registration
from scripts import eval_policy, replay_seeded


class BudgetEnv:
    def __init__(self, max_episode_steps, success_step):
        self.unwrapped = self
        self.cfg = SimpleNamespace(task_program=None)
        self.max_episode_steps = max_episode_steps
        self.success_step = success_step
        self.steps = 0

    def reset(self, *, seed, options):
        self.steps = 0
        return {}, {}

    def step(self, action):
        self.steps += 1
        return (
            {}, 0, torch.tensor([False]),
            torch.tensor([self.steps >= self.max_episode_steps]),
            {"elapsed_steps": torch.tensor([self.steps])},
        )

    def get_wrapper_attr(self, name):
        return getattr(self, name)

    def is_task_success(self):
        return self.steps == self.success_step

    def close(self):
        pass


@pytest.mark.parametrize(
    "policy_limit, success_step, success",
    [(3, 3, True), (3, 4, False), (5, 5, False), (None, 5, False)],
)
def test_policy_budget_and_environment_truncation(
    monkeypatch, tmp_path, policy_limit, success_step, success
):
    config = {
        "policy_name": "test_policy",
        "task_name": "other_tasks/manipulate_pipette_two_beaker",
        "setting": "clear",
        "max_episodes": 1,
        "eval_fixed_episode_seed": 19,
        "eval_max_steps": policy_limit,
        "eval_result_dir": str(tmp_path),
    }

    def run_expert(env):
        for _ in range(4):
            _, _, _, truncated, _ = env.step(None)
            if truncated.any():
                return SimpleNamespace(
                    completed=False, success=[False], terminal_reason="truncated",
                    length=env.steps,
                )
        return SimpleNamespace(
            completed=True, success=[True], terminal_reason="success", length=env.steps,
        )

    def run_policy_chunk(env, model, obs):
        for _ in range(10):
            obs, _, _, truncated, info = env.step(None)
            if truncated.any():
                break
        rollout_steps.append(int(info["elapsed_steps"].item()))
        return obs, info, truncated, []

    rollout_steps = []
    policy = SimpleNamespace(
        get_model=lambda config: None,
        reset_model=lambda model: None,
        eval=run_policy_chunk,
    )
    monkeypatch.setattr(eval_policy, "parse_args_and_config", lambda: config)
    monkeypatch.setattr(eval_policy, "load_policy_adapter", lambda name: policy)
    monkeypatch.setattr(registration, "discover_task_packages", lambda: None)
    monkeypatch.setattr(registration, "execute_init_hooks", lambda: None)
    monkeypatch.setattr(
        eval_policy.gym_utils,
        "build_env_cfg_from_args",
        lambda args: (object(), {"id": "test", "max_episode_steps": 5}, None),
    )
    monkeypatch.setattr(
        eval_policy.gym, "make",
        lambda id, cfg, max_episode_steps=5: BudgetEnv(max_episode_steps, success_step),
    )
    monkeypatch.setattr(eval_policy, "suppress_expert_output", nullcontext)
    monkeypatch.setattr(demo, "execute_demo_episode", run_expert)

    eval_policy.main()

    (result_path,) = tmp_path.rglob("evaluation_metrics.json")
    result = json.loads(result_path.read_text())
    assert result["feasibility_filter"]["skipped_seed_count"] == 0
    assert result["episodes"][0]["seed"] == 19
    assert result["episodes"][0]["expert_plan_steps"] == 4
    assert rollout_steps == [policy_limit or 5]
    assert result["episodes"][0]["success"] is success


@pytest.mark.parametrize(
    "category, uid",
    [("rigid_objects", "beaker"), ("articulations", "pipette"), ("cables", "wire")],
)
@pytest.mark.parametrize("recorded_reset", [False, True])
def test_replay_rejects_missing_entities_before_state_access(
    monkeypatch, category, uid, recorded_reset
):
    expected = TensorDict(
        {category: {uid: {"pose": torch.zeros(1, 7)}}}, batch_size=[1]
    )
    env = SimpleNamespace(
        sim=SimpleNamespace(
            get_rigid_object_uid_list=lambda: [],
            get_articulation_uid_list=lambda: [],
            get_cable_object_uid_list=lambda: [],
        )
    )

    def unexpected_state_access(*args):
        pytest.fail("The scene must be validated before accessing simulator state")

    monkeypatch.setattr(replay_seeded, "restore_trajectory_state", unexpected_state_access)
    monkeypatch.setattr(replay_seeded, "capture_trajectory_state", unexpected_state_access)

    with pytest.raises(ValueError, match=f"missing recorded {category}.*{uid}"):
        replay_seeded.verify_initial_state(env, expected, recorded_reset=recorded_reset)


@pytest.mark.parametrize(
    "module_name, env_name, adapter_name, program_name, segment_name, expected_motion",
    [
        (
            "carry_pour_programs",
            "HandleBasket",
            "_BASKET_ADAPTER",
            "_BASKET_PROGRAM",
            "clear_left_arm",
            ((95, 2.0), (50, 2.0)),
        ),
        (
            "pipette_program",
            "ManipulatePipette",
            "_ADAPTER",
            "_PROGRAM",
            "press_plunger",
            ((50, 1.2), (50, 0.8)),
        ),
        (
            "placement_programs",
            "SampleLoading",
            "_TUBE_ADAPTER",
            "_TUBE_PROGRAM",
            "hand_over_test_tube",
            ((60, 1.2), (98, 1.2)),
        ),
    ],
)
def test_expert_bridge_selects_motion_preset_for_one_occurrence(
    module_name, env_name, adapter_name, program_name, segment_name, expected_motion
):
    from importlib import import_module

    from embodichain.lab.task_program.integrations.invocation_policy import (
        BoundInvocationPolicies,
    )

    module = import_module(f"robosynchallenge.{module_name}")
    env_type = getattr(module, env_name)
    registration = getattr(module, adapter_name).registration
    program = registration.catalog.preflight(getattr(module, program_name))
    segment = next(s for s in program.iter_segments() if s.name == segment_name)
    calls = []

    def create_bridge(compiled, *, invocation_policy_bindings, **kwargs):
        BoundInvocationPolicies(compiled, invocation_policy_bindings)
        calls.extend(invocation_policy_bindings)
        return object()

    env = SimpleNamespace(
        cfg=SimpleNamespace(task_program_execution="expert"),
        num_envs=1,
        call_motion_presets=env_type.call_motion_presets,
        _checked_task_program_adapter=lambda: SimpleNamespace(
            create_bridge=create_bridge
        ),
    )
    env_type.create_task_program_bridge(env, program)

    assert len(calls) == 1
    assert calls[0].invocation_id == f"{program.program_id}/{segment.segment_id}:0"
    policy_by_id = {
        preset.preset_id: preset.motion_policy
        for preset in registration.robot_profile_binding.presets
    }
    selected = (
        policy_by_id[program.integration.runtime_preset],
        policy_by_id[calls[0].preset_id],
    )
    assert (
        tuple((p.sample_count, p.acceleration_limit) for p in selected)
        == expected_motion
    )


def test_water_pouring_cup_grasp_follows_arm_bearing():
    from embodichain.lab.sim.atomic_skills import AntipodalAffordance, ObjectSemantics
    from embodichain.lab.task_program.semantics.calls import RegisteredSemanticCall

    from robosynchallenge.carry_pour_programs import CupPickup, _POUR_ADAPTER

    preset = _POUR_ADAPTER.registration.robot_profile_binding.presets[0]
    options = preset.skill_option_template(CupPickup.call_id)
    assert options.approach_along_grasp_axis

    bases = torch.tensor([[0.2, 0.3, 0.83], [0.1, 0.3, 0.83], [0.3, 1.0, 0.83]])

    def compute_ik(*, pose, joint_seed, name, env_ids, continuous):
        assert name == "left_arm" and continuous
        assert pose.shape == (14, 3, 4, 4)
        assert env_ids.tolist() == [2] * 7 + [0] * 7
        assert joint_seed.shape == (14, 6)
        reachable = torch.ones((14, 3), dtype=torch.bool)
        reachable[7, 0] = False
        reachable[8, 2] = False
        return reachable, None

    robot = SimpleNamespace(
        get_link_pose=lambda name: bases, compute_batch_ik=compute_ik
    )
    semantics = ObjectSemantics(
        affordance=AntipodalAffordance(), geometry={}, entity_id="cup"
    )
    pickup = CupPickup(robot, semantics)
    cups = torch.eye(4).repeat(2, 1, 1)
    cups[0, :2, :2] = torch.tensor([[0.0, -1.0], [1.0, 0.0]])
    cups[1, :2, :2] = -torch.eye(2)
    cups[:, :3, 3] = torch.tensor([[0.65, 1.0, 0.87], [0.6, -0.1, 0.87]])
    context = SimpleNamespace(
        scene=SimpleNamespace(entities={"cup": SimpleNamespace(pose=cups)}),
        env_ids=torch.tensor([2, 0]),
        robot=SimpleNamespace(qpos=torch.zeros(2, 6)),
    )
    arm = SimpleNamespace(control_part="left_arm", joint_ids=tuple(range(6)))
    resource = SimpleNamespace(
        endpoints={"motion": SimpleNamespace(runtime_target=arm)}
    )
    bound = SimpleNamespace(binding=SimpleNamespace(resources={"primary": resource}))
    call = RegisteredSemanticCall(call_id=CupPickup.call_id)
    result = pickup.lower(call, context=context, bound=bound, option_template=options)
    grasps = result.goal.grasp_xpos

    torch.testing.assert_close(grasps[:, :3, 3], cups[:, :3, 3])
    approach = grasps[:, :3, 2]
    pitch = torch.rad2deg(approach[:, 2].asin())
    yaw = torch.rad2deg(torch.atan2(approach[:, 1], approach[:, 0]))
    torch.testing.assert_close(pitch, torch.tensor([-18.66, -18.66]), atol=0.02, rtol=0)
    torch.testing.assert_close(yaw, torch.tensor([-2.20, -39.20]), atol=0.02, rtol=0)
    assert result.failed_preconditions == {}
    assert result.registered_effect.held_objects[0].object_id == "cup"


def test_cutlery_clearance_checks_interior_samples():
    from robosynchallenge.cutlery_parallel import _lanes_are_clear

    left_low = torch.zeros(3, 1, 3)
    right_low = torch.tensor([[[0.2, 0.0, 0.0]]]).repeat(3, 1, 1)
    left = (left_low, left_low + 0.1)
    assert _lanes_are_clear(left, (right_low, right_low + 0.1))

    right_low[1, 0, 0] = 0.09
    assert not _lanes_are_clear(left, (right_low, right_low + 0.1))


def test_two_beaker_pipette_uses_its_registered_policy(monkeypatch):
    from embodichain.lab.gym.envs import EmbodiedEnv

    from robosynchallenge.experimental_programs import (
        _TRANSFER_ADAPTER,
        _TRANSFER_PROGRAM,
        TransferPipette,
    )

    program = _TRANSFER_ADAPTER.registration.catalog.preflight(_TRANSFER_PROGRAM)
    env = object.__new__(TransferPipette)
    sdk_bridge = object()

    def create_sdk_bridge(self, compiled, **kwargs):
        assert compiled is program
        return sdk_bridge

    monkeypatch.setattr(EmbodiedEnv, "create_task_program_bridge", create_sdk_bridge)
    assert env.create_task_program_bridge(program) is sdk_bridge


def test_recorded_basket_pose_refreshes_displacement_baseline(monkeypatch):
    from robosynchallenge.carry_pour_programs import HandleBasket

    pose = torch.tensor([[0.0, 0.04, 0.0, 0.0, 0.0, 0.0, 1.0]])
    expected = TensorDict(
        {"rigid_objects": {"basket": {"pose": pose.clone()}}}, batch_size=[1]
    )
    basket = pose.clone().zero_()
    env = SimpleNamespace(
        device="cpu",
        num_envs=1,
        sim=SimpleNamespace(get_rigid_object_uid_list=lambda: ["basket"]),
        _initial_y=torch.tensor([0.0]),
        _stable_steps=torch.tensor([55]),
        _basket=SimpleNamespace(get_local_pose=lambda: basket),
        _milk=SimpleNamespace(get_local_pose=lambda: basket + basket.new_tensor(
            [[0, 0, 0.02, 0, 0, 0, 0]]
        )),
    )
    env.sim.get_articulation_uid_list = lambda: []
    env.sim.get_cable_object_uid_list = lambda: []
    env.on_replay_state_restored = MethodType(HandleBasket.on_replay_state_restored, env)
    monkeypatch.setattr(
        replay_seeded, "restore_trajectory_state",
        lambda task, state: basket.copy_(state["rigid_objects", "basket", "pose"]),
    )
    monkeypatch.setattr(
        replay_seeded, "capture_trajectory_state",
        lambda task, state, rows: state["rigid_objects", "basket", "pose"].copy_(basket),
    )

    replay_seeded.verify_initial_state(env, expected, recorded_reset=True)
    assert env._stable_steps.item() == 0
    basket[0, 1] = 0.17
    for _ in range(55):
        _, _, metrics = HandleBasket.compute_task_state(env)
    assert metrics["basket_displacement_y_m"].item() == pytest.approx(0.13)
    assert not HandleBasket.is_task_success(env).item()


@pytest.mark.parametrize("lift, success", [(0.02, False), (0.04, True)])
def test_recorded_bottle_pose_refreshes_lift_baseline(lift, success):
    from robosynchallenge.carry_pour_programs import WaterPouring, _BOTTLE_MOUTH_HEIGHT

    pose = torch.tensor([[0.0, 0.0, 0.83, 0.0, 0.0, 0.0, 1.0]])
    restored = pose.clone()
    restored[0, 2] = 0.87
    robot_pose = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]])
    qpos = torch.zeros(1, 14)
    expected = TensorDict(
        {
            "robot": {"root_pose": robot_pose.clone(), "qpos": qpos.clone()},
            "rigid_objects": {"bottle": {"pose": restored}},
        },
        batch_size=[1],
    )
    bottle = torch.eye(4)[None]
    cup = torch.eye(4)[None]
    cup[0, 1, 3] = _BOTTLE_MOUTH_HEIGHT
    cup[0, 2, 3] = 0.75

    def bottle_pose(to_matrix=False):
        if to_matrix:
            bottle[:, :3, 3] = pose[:, :3]
            return bottle
        return pose

    rigid_bottle = SimpleNamespace(get_local_pose=bottle_pose, set_local_pose=pose.copy_)
    env = SimpleNamespace(
        device="cpu",
        num_envs=1,
        sim=SimpleNamespace(
            get_rigid_object_uid_list=lambda: ["bottle"],
            get_articulation_uid_list=lambda: [],
            get_cable_object_uid_list=lambda: [],
            _rigid_objects={"bottle": rigid_bottle},
        ),
        robot=SimpleNamespace(
            get_local_pose=lambda: robot_pose,
            set_local_pose=robot_pose.copy_,
            get_qpos=lambda: qpos,
            set_qpos=lambda value, *, target: qpos.copy_(value),
            get_link_pose=lambda name: pose,
        ),
        _bottle=rigid_bottle,
        _cup=SimpleNamespace(get_local_pose=lambda **kwargs: cup),
        _initial_bottle_z=pose[:, 2].clone(),
        _grasped=torch.tensor([True]),
        _lost_grasp=torch.tensor([True]),
        _poured=torch.tensor([True]),
        _success=torch.tensor([True]),
    )
    env.on_replay_state_restored = MethodType(WaterPouring.on_replay_state_restored, env)
    replay_seeded.verify_initial_state(env, expected, recorded_reset=True)
    assert env._initial_bottle_z.item() == pytest.approx(0.87)
    assert not any(flag.item() for flag in (env._grasped, env._lost_grasp, env._poured, env._success))

    pose[0, 2] += lift
    WaterPouring.compute_task_state(env)
    bottle[0, :3, :3] = torch.tensor([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    WaterPouring.compute_task_state(env)
    assert WaterPouring.is_task_success(env).item() == success


@pytest.mark.parametrize("policy", ["pi0", "pi05"])
@pytest.mark.parametrize("mode", ["train", "stats"])
@pytest.mark.parametrize("equals", [True, False])
@pytest.mark.parametrize("path", ["data with spaces/dataset", "~/data with spaces/dataset"])
def test_openpi_resolves_dataset_root_before_chdir(
    monkeypatch, tmp_path, policy, mode, equals, path
):
    repo = Path(__file__).resolve().parents[1]
    mock_uv = tmp_path / "uv"
    mock_uv.write_text('#!/bin/bash\nprintf "%s\\0" "$PWD" "$@"\n')
    mock_uv.chmod(0o755)
    caller = tmp_path / "caller"
    caller.mkdir()
    flag = "--data.dataset-root" if mode == "train" else "--dataset-root"
    args = [f"{flag}={path}"] if equals else [flag, path]
    resolved = path if path.startswith("~/") else str(caller / path)
    expected = [f"{flag}={resolved}"] if equals else [flag, resolved]
    prefix = ["/bin/bash", str(repo / "launch/openpi.sh"), policy, mode]
    if mode == "train":
        prefix.extend(("config", "run", "3"))
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    output = subprocess.check_output([*prefix, *args], cwd=caller).decode().split("\0")
    assert output[0] == str(repo / "policy" / policy)
    assert output[-len(expected) - 1:-1] == expected


def test_sample_loading_rejects_disabled_sensors_before_simulation():
    from robosynchallenge.placement_programs import SampleLoading

    with pytest.raises(ValueError, match="requires a contact sensor.*--disable_sensor"):
        SampleLoading(SimpleNamespace(enable_sensor=False))


@pytest.mark.parametrize(
    "xy, finger_contact, success",
    [
        ((0.030, 0.0), False, False),
        ((0.01105, -0.0001), True, False),
        ((0.0997, 0.0209), False, True),
    ],
)
def test_sample_loading_requires_an_unheld_tube_in_an_opening(
    monkeypatch, xy, finger_contact, success
):
    from robosynchallenge.placement_programs import MeasuredPlacementEnv, SampleLoading

    monkeypatch.setattr(
        MeasuredPlacementEnv, "is_task_success", lambda self, **kwargs: torch.tensor([True])
    )
    env = object.__new__(SampleLoading)
    env.sim = SimpleNamespace(device="cpu")
    env.cfg = SimpleNamespace(events=None)
    env._num_envs = 1
    env._seated_steps = torch.tensor([0])
    env._seating_metrics = None
    tube = torch.eye(4)[None]
    tube[0, :3, 3] = torch.tensor([*xy, 0.067])
    env._tube = SimpleNamespace(
        get_local_pose=lambda **kwargs: tube,
        body_data=SimpleNamespace(lin_vel=torch.zeros(1, 3), ang_vel=torch.zeros(1, 3)),
    )
    env._rack = SimpleNamespace(get_local_pose=lambda **kwargs: torch.eye(4)[None])
    env._tube_ids = torch.tensor([[1]])
    env._finger_ids = torch.tensor([[3, 4]])
    touching = torch.tensor([[True, finger_contact]])
    contacts = {"is_valid": touching, "user_ids": torch.tensor([[[1, 2], [3, 1]]])}
    env._tube_contact = SimpleNamespace(get_data=lambda: contacts)

    for step in range(1, 6):
        env._after_observation(None)
        env.compute_task_state()
        env.compute_task_state()
        assert env.is_task_success().item() == (success and step == 5)
    touching[0, 1] = True
    env._after_observation(None)
    assert not env.is_task_success().item()


def test_released_processor_fingerprints_are_sha256():
    from policy.lerobot_checkpoint import _PUBLISHED_GRIPPER_ENCODINGS

    assert all(re.fullmatch("[0-9a-f]{64}", digest) for digest in _PUBLISHED_GRIPPER_ENCODINGS)


def test_published_checkpoints_declare_gripper_units():
    from policy import lerobot_checkpoint

    root = os.environ.get("ROBOSYN_PUBLISHED_CHECKPOINTS")
    if not root:
        pytest.skip("Set ROBOSYN_PUBLISHED_CHECKPOINTS to the downloaded ACT/DP releases.")

    seen = {}
    for policy in ("ACT", "DP"):
        for checkpoint in sorted(Path(root).glob(f"{policy}_sim_*")):
            task = checkpoint.name.split("_sim_", 1)[1]
            processor = checkpoint / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
            expected = "meters" if task in {"click_bell", "table_rearrangement"} else "normalized"
            digest = sha256(processor.read_bytes()).hexdigest()
            assert lerobot_checkpoint._PUBLISHED_GRIPPER_ENCODINGS.get(digest) == expected, checkpoint.name
            assert lerobot_checkpoint.gripper_action_encoding(checkpoint) == expected
            seen[digest] = expected

    assert seen == lerobot_checkpoint._PUBLISHED_GRIPPER_ENCODINGS


def test_checkpoint_declares_gripper_units_at_the_controller_boundary(tmp_path, monkeypatch):
    from policy import lerobot_checkpoint

    processor = tmp_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    processor.write_bytes(b"unit opening processor")
    monkeypatch.setitem(
        lerobot_checkpoint._PUBLISHED_GRIPPER_ENCODINGS,
        sha256(processor.read_bytes()).hexdigest(),
        "normalized",
    )
    task = SimpleNamespace(
        device="cpu",
        active_joint_ids=[7, 4, 12, 13],
        robot=SimpleNamespace(
            get_joint_ids=lambda name, remove_mimic: {"left_eef": [4], "right_eef": [13]}[name]
        ),
        single_action_space=SimpleNamespace(
            low=np.array([-3.0, 0.0, -3.0, 0.0]),
            high=np.array([3.0, 0.05, 3.0, 0.05]),
        ),
    )
    env = SimpleNamespace(unwrapped=task)
    encoding = lerobot_checkpoint.gripper_action_encoding(tmp_path)
    action = torch.tensor([[0.2, 0.5, -0.4, 0.5]])
    meters = torch.tensor([[0.2, 0.025, -0.4, 0.025]])
    torch.testing.assert_close(lerobot_checkpoint.controller_action(action, env, encoding), meters)
    assert action[0, 1].item() == 0.5
    processor.write_bytes(b"unknown processor")
    with pytest.raises(ValueError, match="Specify --gripper_action_encoding"):
        lerobot_checkpoint.gripper_action_encoding(tmp_path)
    encoding = lerobot_checkpoint.gripper_action_encoding(tmp_path, "meters")
    torch.testing.assert_close(lerobot_checkpoint.controller_action(meters, env, encoding), meters)


@pytest.mark.parametrize(
    "policy, dataset_id, override, expected",
    [
        ("act", "han-xudong/cobotmagic_Sim_drawer_open_place", None, "normalized"),
        ("diffusion", "han-xudong/cobotmagic_Sim_water_pouring", None, "normalized"),
        ("diffusion", "han-xudong/cobotmagic_Sim_table_rearrangement", None, "meters"),
        ("act", "custom/dataset", "meters", "meters"),
    ],
)
def test_training_persists_units_in_native_policy_config(tmp_path, monkeypatch, policy, dataset_id, override, expected):
    from lerobot.configs.policies import PreTrainedConfig
    from policy.lerobot_checkpoint import gripper_action_encoding
    from scripts import train_lerobot

    seen = []
    def save_config(config):
        config.validate()
        config.policy.save_pretrained(tmp_path / "pretrained_model")
        seen.append(config)

    monkeypatch.setattr(train_lerobot, "train", SimpleNamespace(__wrapped__=save_config))
    monkeypatch.setattr("sys.argv", ["train_lerobot.py"])
    options = ["--policy.tags=['user-tag']", "--policy.device=cpu"]
    if override is not None:
        options.extend(("--gripper_action_encoding", override))
    train_lerobot.run_training(policy, dataset_id, tmp_path / "run", options)
    assert len(seen) == 1
    saved = tmp_path / "pretrained_model"
    assert gripper_action_encoding(saved) == expected
    assert "user-tag" in PreTrainedConfig.from_pretrained(saved).tags


def test_recorded_replay_restores_before_saving_initial_observation(monkeypatch):
    task = SimpleNamespace(qpos=0.1)
    frames = []
    first_action_state = []

    def reset(*, seed, options):
        task.qpos = 0.1
        if prepare := options.get("episode_prepare"):
            prepare()
        frames.append(task.qpos)

    def restore(env, qpos, *, recorded_reset):
        assert recorded_reset
        env.qpos = qpos

    env = SimpleNamespace(unwrapped=task, reset=reset)
    monkeypatch.setattr(replay_seeded, "verify_initial_state", restore)
    replay_seeded.reset_for_replay(env, 42, 0.4, recorded_reset=True)
    first_action_state.append(task.qpos)
    assert frames == first_action_state == [0.4]


def test_smolvla_rejects_legacy_checkpoint_before_hub_lookup(monkeypatch, tmp_path):
    from robosynchallenge import hub

    config = {
        "policy_name": "smolvla", "task_name": "click_bell",
        "setting": "clear", "checkpoint_dir": str(tmp_path),
    }
    monkeypatch.setattr(eval_policy, "parse_args_and_config", lambda: config)
    monkeypatch.setattr(eval_policy, "select_cuda_device", lambda cfg: None)
    monkeypatch.setattr(hub, "checkpoint_directory", lambda *args: pytest.fail("Unexpected Hub lookup"))
    with pytest.raises(ValueError, match="--checkpoint_path"):
        eval_policy.main()


def test_recorded_placement_plan_completes_only_after_all_actions():
    from robosynchallenge.placement_programs import MeasuredPlacementEnv

    env = object.__new__(MeasuredPlacementEnv)
    env.sim = SimpleNamespace(device="cpu")
    env._num_envs = 1
    env._active_task_program_bridge = None
    env._elapsed_steps = torch.tensor([0])

    with env.recorded_task_program(12):
        assert not env._task_program_completion_mask().item()
        env._elapsed_steps.fill_(11)
        assert not env._task_program_completion_mask().item()
        env._elapsed_steps.fill_(12)
        assert env._task_program_completion_mask().item()

    assert not env._task_program_completion_mask().item()


@pytest.mark.parametrize(
    "policy_limit, native_limit, expected_step, success",
    [(9, 10, 5, True), (5, 10, 5, True), (4, 10, 4, False), (9, 5, 5, False)],
)
def test_smolvla_stops_on_transient_success_inside_chunk(
    monkeypatch, policy_limit, native_limit, expected_step, success
):
    from policy.rollout import policy_step_succeeded
    from policy.smolvla import deploy_policy

    env = eval_policy.RecordingEnvProxy(
        BudgetEnv(native_limit, success_step=5), max_steps=policy_limit
    )
    model = SimpleNamespace(
        infer=lambda obs, task: [None] * 6,
        image_keys={},
        last_inference_times_s=[],
        last_inference_action_indices=[],
        rescale_gripper=False,
        gripper_indices=(),
        gripper_source_range=(0, 1),
        maybe_print_action_debug=lambda actions: None,
        maybe_print_env_action_debug=lambda action: None,
    )
    env.unwrapped.device = "cpu"
    monkeypatch.setattr(deploy_policy, "encode_obs", lambda *args, **kwargs: {})
    monkeypatch.setattr(deploy_policy, "encode_action", lambda *args, **kwargs: None)
    _, info, truncated, _ = deploy_policy.eval(env, model, {})
    assert env.steps == expected_step
    assert policy_step_succeeded(env, truncated, info) is success
