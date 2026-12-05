"""Run the locked LeRobot trainer with a local or published dataset."""

import argparse
import json
import sys
from pathlib import Path

from lerobot.configs import parser
from lerobot.configs.train import TrainPipelineConfig
from lerobot.scripts.lerobot_train import main as lerobot_main, train
from lerobot.utils.import_utils import register_third_party_plugins

from policy.lerobot_checkpoint import (
    GRIPPER_ENCODINGS,
    GRIPPER_ENCODING_TAG,
    encoding_from_tags,
)
from robosynchallenge.hub import DATASET_REVISION, HUB_OWNER, dataset_source


# Units of the published simulation datasets before LeRobot normalization.
_SIM_ACTION_ENCODINGS = {
    "click_bell": "meters",
    "drawer_open_place": "normalized",
    "handle_basket": "normalized",
    "item_assembly": "normalized",
    "items_handover": "normalized",
    "manipulate_pipette": "normalized",
    "mixer_operating": "normalized",
    "sample_loading": "normalized",
    "table_rearrangement": "meters",
    "water_pouring": "normalized",
}


def dataset_gripper_encoding(dataset):
    if dataset.root is not None:
        meta = Path(dataset.root) / "meta"
        if (meta / "embodichain_episodes.jsonl").is_file():
            info = json.loads((meta / "info.json").read_text())
            if info.get("robot_type") == "cobotmagic":
                return "meters"
        return None

    owner, _, name = dataset.repo_id.partition("/")
    if owner in {HUB_OWNER, "RoboSynChallenge"} and name.startswith("cobotmagic_Sim_"):
        return _SIM_ACTION_ENCODINGS.get(name.removeprefix("cobotmagic_Sim_"))
    return None


class RoboSynTrainConfig(TrainPipelineConfig):
    gripper_encoding_override = None

    def validate(self):
        super().validate()
        if self.policy is None or self.policy.type not in {"act", "diffusion"}:
            return
        tags = self.policy.tags or []
        resumed = encoding_from_tags(tags) if self.resume else None
        encoding = (
            self.gripper_encoding_override or dataset_gripper_encoding(self.dataset) or resumed
        )
        if encoding is None:
            raise ValueError(
                "Cannot determine the training dataset's gripper action encoding. "
                "Specify --gripper_action_encoding meters or normalized."
            )
        if resumed is not None and resumed != encoding:
            raise ValueError(f"Resuming requires the checkpoint's gripper encoding ({resumed}).")
        self.policy.tags = [
            *(tag for tag in tags if not tag.startswith(GRIPPER_ENCODING_TAG)),
            f"{GRIPPER_ENCODING_TAG}{encoding}",
        ]


@parser.wrap()
def train_with_gripper_encoding(cfg: RoboSynTrainConfig, *, declared):
    cfg.gripper_encoding_override = declared
    # The CLI wrapper has already parsed the training arguments into our config.
    return train.__wrapped__(cfg)


def run_training(policy, dataset, output, options):
    repo_id, root = dataset_source(dataset)
    policy_type = [f"--policy.type={policy}"]
    if any(arg == "--policy.path" or arg.startswith("--policy.path=") for arg in options):
        policy_type = []
    dataset_options = [f"--dataset.repo_id={repo_id}", "--dataset.video_backend=pyav"]
    if root is not None:
        dataset_options.append(f"--dataset.root={root}")
    args = [
        *policy_type, "--policy.push_to_hub=false", *dataset_options,
        f"--output_dir={output}", *options, f"--dataset.revision={DATASET_REVISION}",
    ]
    if policy not in {"act", "diffusion"}:
        sys.argv[1:] = args
        return lerobot_main()

    options_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options_parser.add_argument("--gripper_action_encoding", choices=GRIPPER_ENCODINGS)
    declared, lerobot_args = options_parser.parse_known_args(args)
    sys.argv[1:] = lerobot_args
    register_third_party_plugins()
    return train_with_gripper_encoding(declared=declared.gripper_action_encoding)


if __name__ == "__main__":
    run_training(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
