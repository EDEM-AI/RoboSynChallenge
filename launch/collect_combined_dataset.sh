#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
cd "$REPO_ROOT"

if [[ "$#" -eq 1 && ("$1" == "-h" || "$1" == "--help") ]]; then
    echo -e "\n\033[1;33mUsage:\033[0m"
    echo -e "  $0 \033[1;32m<task_name>\033[0m \033[1;34m<clear_episodes>\033[0m \033[1;34m<random_episodes>\033[0m \033[1;34m<output_merge_path_or_id>\033[0m \033[1;35m[extra_args...]\033[0m\n"
    echo -e "This script automatically runs the clear and random settings for a task with specified episodes, finds the newly generated datasets, and merges them using \033[1;32mlerobot-edit-dataset\033[0m.\n"

    source "$SCRIPT_DIR/_print_available_tasks.sh"

    exit 0
fi

if [ "$#" -lt 4 ]; then
    echo -e "\n\033[1;31mError: Missing required arguments.\033[0m"
    echo -e "Run \033[1;35m$0 -h\033[0m for usage details.\n"
    exit 1
fi

TASK_NAME=$1
CLEAR_EPISODES=$2
RANDOM_EPISODES=$3
MERGED_OUTPUT=$4
shift 4
EXTRA_ARGS=("$@")

export HF_LEROBOT_HOME="$REPO_ROOT/lerobot_dataset"
MERGED_OUTPUT="$TASK_NAME/$MERGED_OUTPUT"
if [[ -e "$HF_LEROBOT_HOME/$MERGED_OUTPUT" ]]; then
    echo "Output already exists: $MERGED_OUTPUT" >&2
    exit 1
fi
mkdir -p "$HF_LEROBOT_HOME"
temp=$(mktemp -d "$HF_LEROBOT_HOME/merge_XXXXXXXX")
trap 'rm -rf -- "$temp"' EXIT

echo "========================================="
echo -e "\033[1;36mStep 1: Generating Clear Dataset: max_episodes=$CLEAR_EPISODES\033[0m"
"$SCRIPT_DIR/run_task.sh" "$TASK_NAME" clear 3_0 --max_episodes "$CLEAR_EPISODES" "${EXTRA_ARGS[@]}"
sleep 5;

echo "========================================="
echo -e "\033[1;36mStep 2: Generating Random Dataset: max_episodes=$RANDOM_EPISODES\033[0m"
"$SCRIPT_DIR/run_task.sh" "$TASK_NAME" random 3_0 --max_episodes "$RANDOM_EPISODES" "${EXTRA_ARGS[@]}"
sleep 5;

echo "========================================="
echo -e "\033[1;36mStep 3: Locating newly generated datasets\033[0m"
echo "========================================="
# Assuming the datasets are saved either in lerobot_dataset/
LATEST_DATASETS=$(python scripts/_find_latest_datasets.py "$TASK_NAME" --count 2)

if [[ "$LATEST_DATASETS" == *"ERROR"* ]]; then
    echo -e "\033[1;31mError: Could not find two newly generated datasets to merge.\033[0m"
    exit 1
fi

DATASET_1=$(echo "$LATEST_DATASETS" | head -n 1)
DATASET_2=$(echo "$LATEST_DATASETS" | tail -n 1)

echo -e "Found Dataset 1 (Clear): \033[1;32m$DATASET_1\033[0m"
echo -e "Found Dataset 2 (Random): \033[1;32m$DATASET_2\033[0m"

echo "========================================="
echo -e "\033[1;36mStep 4: Merging datasets\033[0m"
echo "========================================="

for dataset in "$DATASET_1" "$DATASET_2"; do
    if [[ ! "$HF_LEROBOT_HOME/$dataset/meta/info.json" -nt "$temp" ]]; then
        echo "Expected two new recordings." >&2
        exit 1
    fi
done

# LeRobot needs matching features. Keep random-only poses in the source recording.
EXTRA_POSES=$(python - "$DATASET_1" "$DATASET_2" <<'PYTHON'
import json, os, sys
from pathlib import Path

root = Path(os.environ["HF_LEROBOT_HOME"])
clear, random = [json.loads((root / name / "meta/info.json").read_text())["features"] for name in sys.argv[1:]]
print(json.dumps(sorted(k for k in random.keys() - clear.keys() if k.endswith("_pose"))))
PYTHON
)
RANDOM_SOURCE="$DATASET_2"
if [[ "$EXTRA_POSES" != "[]" ]]; then
    RANDOM_SOURCE="${temp##*/}/random"
    lerobot-edit-dataset --repo_id "$DATASET_2" --new_repo_id "$RANDOM_SOURCE" --push_to_hub false \
        --operation.type remove_feature --operation.feature_names "$EXTRA_POSES"
fi

REPO_IDS="['$DATASET_1', '$RANDOM_SOURCE']"
echo -e "Running: \033[1;35mlerobot-edit-dataset --repo_id \"$MERGED_OUTPUT\" --push_to_hub false --operation.type merge --operation.repo_ids \"$REPO_IDS\"\033[0m"

lerobot-edit-dataset --repo_id "$MERGED_OUTPUT" --push_to_hub false --operation.type merge --operation.repo_ids "$REPO_IDS"

# The installed LeRobot CLI merges v3.0 datasets. Keep the original v2.1 outputs.
for dataset in "$DATASET_1" "$DATASET_2" "$MERGED_OUTPUT"; do
    python scripts/convert_lerobot3.0_to_2.1.py --repo-id "$dataset" --root "$HF_LEROBOT_HOME"
    rm -r -- "$HF_LEROBOT_HOME/${dataset}_v3.0"
done

echo -e "\n\033[1;32mSuccessfully merged into: $MERGED_OUTPUT\033[0m"
