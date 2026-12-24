# Collect Data
We provide 1,000 pre-collected trajectories per task as part of the open-source release **RoboSynChallenge** Dataset. The datasets hosted on HuggingFace are available at [here](https://edem-ai.github.io/robosynchallenge.github.io/#/data).

However, we still strongly recommend users to perform data collection themselves.
```bash
bash launch/run_task.sh {task_name} [random|clear] [3_0/2_1] [Other Extra Arguments]
# View supported tasks and extra arguments: bash launch/run_task.sh -h
# bash launch/run_task.sh click_bell clear 3_0
# Collect data for the click_bell task without domain randomization and the data is the LeRobot 3.0 format.
# bash launch/run_task.sh mixer_operating random 2_1
# Collect data for the mixer_operating task involving domain randomization and convert the data to the LeRobot 2.1 format.
```

Recordings are saved under `lerobot_dataset/{task_name}/`. Local collection
supports `clear` and `random` for these ten tasks:

- `click_bell`, `handle_basket`, `water_pouring`, `table_rearrangement`, `items_handover`
- `drawer_open_place`, `mixer_operating`, `item_assembly`, `manipulate_pipette`, `sample_loading`

The published datasets also include `open_pan`. It has no local clear/random
pair in this release. Use `bash launch/run_task.sh -h` to list the available tasks.

With recording enabled, `--max_episodes` counts saved episodes and the
collector retries rejected attempts. With `--filter_dataset_saving`, it
counts attempts and the command exits with an error if any attempt fails.
For a quick recording check, run:

```bash
bash launch/run_task.sh click_bell clear 3_0 --max_episodes 1 --headless
```

The clear and random settings for `handle_basket`, `table_rearrangement` and
`water_pouring` use the RT renderer to avoid camera and mesh initialization
failures observed with the hybrid renderer on RTX 5090. This can change
image appearance and collection speed. Keep the task's renderer when
evaluating a checkpoint against the collected images.

To convert an existing LeRobot v3.0 recording to v2.1, run:

```bash
python scripts/convert_lerobot3.0_to_2.1.py --repo-id {repo_id} --root /path/to/datasets
```
## 🔧 Data Collection Hardware
For GPUs equivalent to the RTX 5060 Ti, limit each collection task to approximately 500 episodes. Setting a much larger batch size per task may cause unexpected program interruptions and compromise collection stability. High-end GPUs at the RTX 4090 tier are not affected by this issue, allowing you to adjust the batch size per task as needed.

If you need to collect large amounts of data using a device like the 5060Ti, please follow this recommended procedure:

① Collect raw data in the LeRobot 3.0 format first;

② Run the merge script to combine data from multiple separate collection batches;

③ Convert the merged full dataset to LeRobot 2.1 format if required for your use case.

## Collect simulation data with depth information

To collect simulation data with depth information, set `enable_depth: true` on the required camera in the `sensor` list of the `cobotmagic.yaml` file selected by `gym_config.json`.

```yaml
sensor:
- sensor_type: Camera
  uid: cam_high
  width: 640
  height: 480
  enable_mask: false
  enable_depth: true
  # Keep the existing camera intrinsics and extrinsics.
```

For details, please visit: [here](https://dexforce.github.io/EmbodiChain/main/tutorial/sensor.html)


For pre-collected simulated and real datasets, see <a href="download_data.html">Download Data</a>.

Use [`launch/collect_combined_dataset.sh`](https://github.com/EDEM-AI/RoboSynChallenge/blob/main/launch/collect_combined_dataset.sh) to collect and merge clear and random episodes for one task. It merges the v3.0 recordings with [lerobot-edit-dataset](https://huggingface.co/docs/lerobot/using_dataset_tools) and converts all three datasets to v2.1. Object poses recorded only in random remain in the separate random dataset.
