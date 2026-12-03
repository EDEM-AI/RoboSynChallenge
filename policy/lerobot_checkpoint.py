"""Load saved LeRobot processors and run policy inference."""

import json
from hashlib import sha256
from pathlib import Path

import torch

from lerobot.policies.factory import make_pre_post_processors


# The published ACT/DP checkpoints declare their training units by action
# processor fingerprint. The processor is also present in local
# copies of a release and stays the same when the Hub namespace changes.
_PUBLISHED_GRIPPER_ENCODINGS = {
    "ba9144aceed120cf327396e0ecacbe419c80ceb1b9e7e97bbf250d5c39d2163c": "normalized",  # ACT drawer_open_place
    "9da4e452e192b2804bfc0395b257fab0c04eb59a21b166b0f2f8e8f483102559": "normalized",  # ACT handle_basket
    "b467db5566e1cc878ce7ad50656027e39c872b2ce8b5487f7400d9b72256ac0f": "normalized",  # ACT item_assembly
    "7c2933ba79843b2c555f8fdbccd80f56953e1271a97d51d8589aa9264c74e937": "normalized",  # ACT items_handover
    "3533d47672042fbb74e7eb3b8269b39e4fe8b43bacc59cb27ebf22cdfcf9c325": "normalized",  # ACT manipulate_pipette
    "ec4738baacfc0c463b097f3ecdd799d97a7c6ad424418759dd1cc49f96fa495e": "normalized",  # ACT mixer_operating
    "52da05d396d3c0e5b67cf72b93756d4b9622995f8d48e09a38a147bc87d36199": "normalized",  # ACT sample_loading
    "6505b1d8f504e877ec891b7bb7a8268bea59d0bba4b700dccd1297a8c1082fe4": "normalized",  # ACT water_pouring
    "984086e86873e73d51b41a0fa0dbbda7129580114f0a6ae486dbc38525cdd918": "normalized",  # DP drawer_open_place
    "531822d2899062678f586d3f67e56e8e94c7c851369a798ec295792d8d350406": "normalized",  # DP handle_basket
    "2b11589a3117d852bbada4d5f2c60fa1f5ec96864f850564dfb664c6ca387e45": "normalized",  # DP item_assembly
    "24c9ff645835a1be686df468930c506729ad6999fe5061cdc476e54f617322cb": "normalized",  # DP items_handover
    "b90a28e65d1aabe33647a060adba1dba44ddc81781b6f98b32049cc0d30d2f3f": "normalized",  # DP manipulate_pipette
    "e790cb67508324a34db556220d8924c349b5215a478302086fcf78d263c914c9": "normalized",  # DP mixer_operating
    "237ec7dad6a69253282f5d17f9e9053cbacd643532fc80d365c909c7c52481f4": "normalized",  # DP sample_loading
    "48344c495f71969ebc9d127301c7298d92d037a28393acbfb0d63d7aa5f2eb24": "normalized",  # DP water_pouring
    "59f413400ab10611ef326ca3f3b2f45e85dc7fe8806687e0a725f96b027fd674": "meters",  # ACT click_bell
    "e9cb19e95aae89aa7fefca4474db1479aeb0c6ed412822d15a2602068de6924a": "meters",  # ACT table_rearrangement
    "c022e04a0f61de8c3c136a52ae85dc2482c4ac7ba0d46ea9a48795038a070de1": "meters",  # DP click_bell
    "c879ffa170f07ca8a17f18cf954b11673e392605590888ebbdb0f443f0ab3b64": "meters",  # DP table_rearrangement
}


GRIPPER_ENCODING_TAG = "robosynchallenge:gripper-action-encoding:"
GRIPPER_ENCODINGS = ("meters", "normalized")


def encoding_from_tags(tags):
    declarations = {
        tag.removeprefix(GRIPPER_ENCODING_TAG)
        for tag in tags or ()
        if tag.startswith(GRIPPER_ENCODING_TAG)
    }
    if not declarations:
        return None
    if len(declarations) != 1 or not declarations.issubset(GRIPPER_ENCODINGS):
        raise ValueError("Conflicting or invalid gripper action encodings in policy tags.")
    return next(iter(declarations))


def gripper_action_encoding(checkpoint_path, declared=None):
    if declared is not None:
        if declared not in GRIPPER_ENCODINGS:
            raise ValueError("gripper_action_encoding must be meters or normalized.")
        return declared
    root = Path(checkpoint_path)
    config = root / "config.json"
    if config.is_file():
        saved = encoding_from_tags(json.loads(config.read_text()).get("tags"))
        if saved is not None:
            return saved
    processor = root / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    if processor.is_file():
        known = _PUBLISHED_GRIPPER_ENCODINGS.get(sha256(processor.read_bytes()).hexdigest())
        if known is not None:
            return known
    raise ValueError(
        f"Cannot determine gripper action encoding for {root}. "
        "Specify --gripper_action_encoding meters or normalized."
    )


def controller_action(action, env, encoding):
    """Convert the two CobotMagic aperture commands using the SDK controller limits."""
    task = env.unwrapped
    result = action.detach().to(device=task.device, dtype=torch.float32)
    if encoding == "meters":
        return result
    gripper_joints = {
        *task.robot.get_joint_ids(name="left_eef", remove_mimic=True),
        *task.robot.get_joint_ids(name="right_eef", remove_mimic=True),
    }
    columns = [
        index for index, joint in enumerate(task.active_joint_ids)
        if joint in gripper_joints
    ]
    if len(columns) != 2:
        raise ValueError("Normalized openings require both CobotMagic gripper joints.")
    limits = task.single_action_space
    low = result.new_tensor(limits.low[columns])
    high = result.new_tensor(limits.high[columns])
    result = result.clone()
    result[:, columns] = torch.lerp(low, high, result[:, columns].clamp(0, 1))
    return result


def load_processors(config, checkpoint_path, device):
    root = Path(checkpoint_path)
    if not all((root / name).is_file() for name in (
        "policy_preprocessor.json", "policy_postprocessor.json"
    )):
        raise FileNotFoundError(
            f"Expected LeRobot preprocessor and postprocessor configs in {root}."
        )
    return make_pre_post_processors(
        config,
        pretrained_path=str(root),
        preprocessor_overrides={"device_processor": {"device": device}},
    )


def select_action(model, batch):
    preprocess, postprocess = model.checkpoint_processors
    return postprocess(model.select_action(preprocess(batch)))


def reset_model(model):
    model.reset()
    for processor in model.checkpoint_processors:
        processor.reset()
