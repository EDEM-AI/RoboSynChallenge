"""Exercise the actual recorder and converter in the simulation environment."""

import json
from pathlib import Path
import runpy

import pytest


def test_split_episodes_between_keyframes(tmp_path):
    av = pytest.importorskip("av")
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    import numpy as np
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    def frames(path):
        with av.open(str(path)) as reader:
            return [frame.to_ndarray(format="rgb24") for frame in reader.decode(video=0)]

    root = tmp_path / "tiny"
    key = "observation.images.cam_high"
    lengths = [10, 13, 8]
    dataset = LeRobotDataset.create(
        "local/tiny",
        root=root,
        fps=10,
        features={
            key: {"dtype": "video", "shape": (48, 64, 3), "names": ["height", "width", "channel"]},
            "observation.state": {"dtype": "float32", "shape": (14,), "names": None},
            "action": {"dtype": "float32", "shape": (14,), "names": None},
        },
        vcodec="h264",
        video_backend="pyav",
    )
    for episode, length in enumerate(lengths):
        for step in range(length):
            dataset.add_frame({
                "observation.state": np.full(14, step, dtype=np.float32),
                "action": np.full(14, episode, dtype=np.float32),
                key: np.full((48, 64, 3), episode * 75 + 2 * step, dtype=np.uint8),
                "task": "test",
            })
        dataset.save_episode()
    dataset.finalize()

    original = [frame for path in sorted((root / "videos").rglob("*.mp4")) for frame in frames(path)]
    assert len(original) == sum(lengths)
    converter = Path(__file__).resolve().parents[1] / "scripts/convert_lerobot3.0_to_2.1.py"
    runpy.run_path(str(converter))["convert_dataset"]("tiny", root=tmp_path)
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1"
    assert info["total_frames"] == len(original)
    assert "cam_high.color" in info["features"]
    assert "observation.qpos" in info["features"]

    offset = 0
    for episode, length in enumerate(lengths):
        name = f"episode_{episode:06d}"
        video = frames(root / f"videos/chunk-000/cam_high.color/{name}.mp4")
        table = pq.read_table(root / f"data/chunk-000/{name}.parquet")
        assert len(video) == len(table) == length
        np.testing.assert_array_equal(video, original[offset:offset + length])
        np.testing.assert_array_equal(table["action"].to_pylist(), np.full((length, 14), episode))
        offset += length
