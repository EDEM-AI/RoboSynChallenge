"""Replay contract tests with real tensors and no simulator or device initialization."""

import importlib
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def replay(monkeypatch):
    runner = SimpleNamespace(replay=Mock())
    monkeypatch.setitem(sys.modules, "embodichain.lab.scripts.run_task", runner)
    monkeypatch.setitem(
        sys.modules, "embodichain.utils.logger", SimpleNamespace(log_info=Mock(), log_warning=Mock())
    )
    # Keep the stand-in local to this test, including after teardown.
    spec = importlib.util.find_spec("robosynchallenge.replay")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def env():
    robot = SimpleNamespace(
        uid="robot",
        dof=4,
        body_data=SimpleNamespace(qpos_limits=torch.tensor([[[-1, 1], [0, 0.04], [0, 0.08], [-1, 1]]])),
        get_joint_ids=lambda name, remove_mimic: [1 if name == "left_eef" else 2],
        get_qpos=lambda: torch.zeros(1, 4),
        get_local_pose=lambda: torch.zeros(1, 7),
        mimic_ids=[3],
        mimic_parents=[1],
        mimic_multipliers=[-1.0],
        mimic_offsets=[0.0],
    )
    return SimpleNamespace(unwrapped=SimpleNamespace(active_joint_ids=[0, 1, 2], robot=robot, device="cpu"))


@pytest.mark.parametrize("mode,steps", [("kinematic", 1), ("control", 1), ("dynamic", 2)])
def test_legacy_replay(tmp_path, replay, env, mode, steps):
    path = tmp_path / "legacy.pt"
    state = torch.tensor([[0.1, 0.5, 0.25], [float("nan"), 0.0, 0.0]])
    action = torch.tensor([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    torch.save({"state": state, "action": action, "reward": torch.zeros(2)}, path)
    replay.replay_trajectory(env, path, mode)
    call = replay.replay_native_trajectory.call_args
    assert call.kwargs == {"mode": mode}
    data = call.args[1]
    assert data["meta"]["lengths"] == [steps]
    assert tuple(data["states"].batch_size) == (1, steps)
    torch.testing.assert_close(data["actions"], action[None, :steps])
    qpos = data["states"]["robot"]["qpos"]
    torch.testing.assert_close(qpos[0, 0], torch.tensor([0.1, 0.02, 0.02, -0.02]))
    assert torch.isfinite(qpos).all()


def test_native_replay_preserves_path_and_mode(tmp_path, replay, env):
    path = tmp_path / "native.pt"
    torch.save({"states": {}, "actions": [], "meta": {}}, path)
    replay.replay_trajectory(env, path, "dynamic")
    replay.replay_native_trajectory.assert_called_once_with(env, path, mode="dynamic")


@pytest.mark.parametrize("action", [torch.zeros(2, 2), torch.zeros(3, 3), torch.full((2, 3), float("inf"))])
def test_invalid_action_does_not_replay(replay, env, action):
    with pytest.raises(ValueError):
        replay.replay_trajectory(env, {"state": torch.zeros(2, 3), "action": action})
    replay.replay_native_trajectory.assert_not_called()
