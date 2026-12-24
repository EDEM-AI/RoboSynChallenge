## Task Trajectory Implementation

This example follows the dual-arm fixture assembly task in `configs/item_assembly/`.

##  📃 Core Files

1. `clear/gym_config.json` and `random/gym_config.json` select the registered `ItemAssembly` environment, scene objects, randomization and recording settings. Both use `cobotmagic.yaml` for the robot and cameras.
2. `action_config.json` binds the objects and skills used by the Task Program. For example, the sleeve corresponds to the simulator object `guijiao1`.
3. `program.yaml` defines the order of the segments. The first segment picks the sleeve with the right arm and verifies that it has moved up by at least 4 cm.
4. `execution_policy.yaml` selects the motion and recovery settings.
5. `robosynchallenge/tasks/item_assembly/action_bank.py` registers the task-specific skill implementations. The environment in `item_assembly.py` checks alignment and contact and manages the rigid constraint.

### Collect and replay

Run both commands from the repository root in the simulation environment.

```bash
bash launch/run_task.sh item_assembly clear 2_1 --headless --max_episodes 1 --record_trajectory --trajectory_save_dir ./trajectories
bash launch/replay_task.sh item_assembly clear ./trajectories/traj_env0_000000.pt --headless --replay_mode dynamic
```

Use the path reported by the recorder when replaying a different episode. LeRobot datasets and simulator trajectories are saved separately.
