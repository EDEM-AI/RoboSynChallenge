"""Exercise the runner without starting a simulator."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.run_env import collect


@pytest.fixture
def generator(monkeypatch):
    generate = Mock()
    monkeypatch.setitem(
        sys.modules,
        "embodichain.lab.scripts.run_task",
        SimpleNamespace(generate_function=generate),
    )
    return generate


def test_no_recorder_reports_rejections_after_requested_attempts(generator):
    generator.side_effect = [False, True, False]
    env = Mock()
    with pytest.raises(RuntimeError, match="rejected 2/3"):
        collect(env, 3, recording=False)
    assert [call.kwargs["time_id"] for call in generator.call_args_list] == [0, 1, 2]
    env.reset.assert_called_once_with(options={"save_data": False})


def test_no_recorder_success(generator):
    generator.return_value = True
    collect(Mock(), 2, recording=False)
    assert generator.call_count == 2


def test_recorder_retries_rejected_batch_and_caps_last_batch(generator):
    generator.side_effect = [False, True, True]
    env = Mock()
    env.unwrapped.num_envs = 2
    collect(env, 3, recording=True)
    assert [
        (call.kwargs["time_id"], call.kwargs["save_env_ids"])
        for call in generator.call_args_list
    ] == [(0, (0, 1)), (0, (0, 1)), (2, (0,))]
