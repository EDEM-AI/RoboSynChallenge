"""Read legacy config with the tutorial's LeRobot version, without a model download."""

import json
from unittest.mock import Mock

import pytest

from policy.smolvla.smolvla_worker import _load_policy


def test_published_smolvla_config(tmp_path):
    module = pytest.importorskip("lerobot.policies.smolvla.configuration_smolvla")
    policy = Mock(config_class=module.SmolVLAConfig)
    path = tmp_path / "config.json"
    original = json.dumps({"type": "smolvla", "device": "cuda", "pretrained_revision": None})
    path.write_text(original)

    _load_policy(policy, str(tmp_path), "cpu")

    parsed = policy.from_pretrained.call_args.kwargs["config"]
    assert isinstance(parsed, module.SmolVLAConfig)
    assert parsed.device == "cpu"
    assert path.read_text() == original


@pytest.mark.parametrize("field", [{"pretrained_revision": "specific-revision"}, {"unknown_field": None}])
def test_smolvla_does_not_drop_other_fields(tmp_path, field):
    module = pytest.importorskip("lerobot.policies.smolvla.configuration_smolvla")
    from draccus.utils import DecodingError

    policy = Mock(config_class=module.SmolVLAConfig)
    config = {"type": "smolvla", "device": "cpu", **field}
    (tmp_path / "config.json").write_text(json.dumps(config))
    if "pretrained_revision" in field and "pretrained_revision" in module.SmolVLAConfig.__dataclass_fields__:
        _load_policy(policy, str(tmp_path), "cpu")
        assert policy.from_pretrained.call_args.kwargs["config"].pretrained_revision == "specific-revision"
    else:
        with pytest.raises(DecodingError):
            _load_policy(policy, str(tmp_path), "cpu")
        policy.from_pretrained.assert_not_called()
