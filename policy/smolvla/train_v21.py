"""Run LeRobot's v3 trainer on a temporary view of a challenge v2.1 dataset."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import pyarrow.parquet as pq


def prepare(source: Path, root: Path, repo_id: str, names: dict[str, str]) -> None:
    # The official converter moves its input aside. Only stage files in the
    # temporary directory, never run it on the user's training data.
    (root / "meta").mkdir(parents=True)
    for name in ("tasks.jsonl", "episodes.jsonl"):
        (root / "meta" / name).symlink_to(source / "meta" / name)

    # LeRobot infers a new policy's inputs before applying any processor.
    def rename(fields):
        return {names.get(key, key): value for key, value in fields.items()}

    info = json.loads((source / "meta/info.json").read_text())
    info["features"] = rename(info["features"])
    (root / "meta/info.json").write_text(json.dumps(info))
    with (
        (source / "meta/episodes_stats.jsonl").open() as src,
        (root / "meta/episodes_stats.jsonl").open("w") as dst,
    ):
        for line in src:
            row = json.loads(line)
            row["stats"] = rename(row["stats"])
            dst.write(json.dumps(row) + "\n")

    for path in (source / "data").glob("*/*.parquet"):
        output = root / path.relative_to(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        table = pq.read_table(path)
        pq.write_table(table.rename_columns([names.get(k, k) for k in table.column_names]), output)
    for camera in (source / "videos").glob("*/*"):
        chunk = root / "videos" / camera.parent.name
        chunk.mkdir(parents=True, exist_ok=True)
        (chunk / names.get(camera.name, camera.name)).symlink_to(camera)
    # LeRobot 0.4 accepts the dataset parent. The newer CLI takes its full path.
    try:
        from lerobot.datasets.v30.convert_dataset_v21_to_v30 import convert_dataset
    except ModuleNotFoundError:
        from lerobot.scripts.convert_dataset_v21_to_v30 import convert_dataset

        convert_dataset(repo_id, root=root, push_to_hub=False)
    else:
        convert_dataset(root.name, root=root.parent, push_to_hub=False)


if __name__ == "__main__":
    source, repo_id, mapping, *command = sys.argv[1:]
    with TemporaryDirectory(prefix="smolvla-") as folder:
        root = Path(folder) / "dataset"
        prepare(Path(source), root, repo_id, json.loads(mapping))
        subprocess.run([*command, f"--dataset.root={root}"], check=True)
