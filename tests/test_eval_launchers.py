import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("policy", ["act", "dp", "pi0", "pi05", "smolvla"])
@pytest.mark.parametrize("gpu", [[], ["3"]])
@pytest.mark.parametrize("extra", [[], ["--max_episodes", "3"]])
def test_optional_gpu_and_overrides(tmp_path, policy, gpu, extra):
    capture = tmp_path / "capture"
    capture.write_text('#!/bin/bash\nprintf "%s\\n" "$CUDA_VISIBLE_DEVICES" "$@" > "$CAPTURE"\n')
    capture.chmod(0o700)
    output = tmp_path / "arguments"
    model = ["train_config", "model"] if policy.startswith("pi") else [str(tmp_path)]
    subprocess.run(
        ["bash", str(ROOT / "policy" / policy / "eval.sh"), "click_bell", "clear", *model, *gpu, *extra],
        env={**os.environ, "PYTHON_BIN": str(capture), "CAPTURE": str(output)},
        check=True,
    )
    device, *args = output.read_text().splitlines()
    assert args.count("click_bell") == args.count("clear") == 1
    expected = gpu[0] if gpu else "0"
    if policy == "smolvla":
        assert args[args.index("--gpu_id") + 1] == expected
    else:
        assert device == expected
    assert args.count("--max_episodes") == bool(extra)
    if extra:
        assert args[-2:] == extra


def test_policies_inherit_task_renderer():
    import yaml

    # Glass tasks require the RT renderer configured in gym_config.json.
    for policy in ("act", "dp", "smolvla"):
        config = yaml.safe_load((ROOT / "policy" / policy / "deploy_policy.yml").read_text())
        assert config.get("renderer") is None, policy
