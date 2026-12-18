# Installation

Our simulation environment depends on and is built on top of [**EmbodiChain**](https://dexforce.github.io/EmbodiChain/), which is installed with the `RoboSynChallenge` extension.

## Choose your setup

Based on the [**EmbodiChain installation guide**](https://dexforce.github.io/EmbodiChain/main/quick_start/install.html), we offer two installation methods:

| Path | Best for | Notes |
|------|----------|-------|
| **Docker** | First run, reproducible GPU sim | CUDA 12.8 and Vulkan with a Python 3.11 virtual environment |
| **Local + [uv](https://github.com/astral-sh/uv)** | Day-to-day development | Fast installs; recommended with a virtual environment |

## Docker (Recommended)

### Prerequisites
- [Docker](https://docs.docker.com/engine/install/) with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- NVIDIA driver ≥ 535 on the host
- For **GUI** runs: working X11 forwarding (`DISPLAY`, `~/.Xauthority`, `/tmp/.X11-unix`)
- For **headless** servers: no display required; use `--headless` in scripts

### 1. Construct docker container

We use [**EmbodiChain**](https://dexforce.github.io/EmbodiChain/main/quick_start/install.html) v0.3.3 for simulation.

```bash
docker pull dexforce/embodichain:ubuntu22.04-cuda12.8-py312
# The pre-configured image includes CUDA 12.8, Vulkan-related mounts, and dependencies needed for GPU simulation and rendering.
```

Then, open the container using the image and mount the local workspace.
```bash
mkdir RoboSynChallenge_ws && cd RoboSynChallenge_ws
git clone https://github.com/DexForce/EmbodiChain.git
cd EmbodiChain
git checkout tags/v0.3.3
./docker/docker_run.sh <container_name> <data_path>
# This will mount <data_path> to the /root/workspace directory in <container_name> container.
# We recommend setting <data_path> to the RoboSynChallenge_ws/ directory and placing EmbodiChain and RoboSynChallenge there.
```

### 2. Install RoboSynChallenge

Inside the container, install the `RoboSynChallenge` package:

```bash
cd /root/workspace
git clone https://github.com/EDEM-AI/RoboSynChallenge.git
cd RoboSynChallenge
uv venv --python 3.11 /opt/robosyn-venv
source /opt/robosyn-venv/bin/activate
uv pip install -e . --torch-backend=cu128 --allow-insecure-host pyp.open3dv.site:2345
```

## Local installation

Use a dedicated virtual environment to avoid conflicts with system Python packages.

### 1. Create a virtual environment

**With uv (recommended):**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
mkdir RoboSynChallenge_ws && cd RoboSynChallenge_ws
git clone https://github.com/EDEM-AI/RoboSynChallenge.git
cd RoboSynChallenge
uv venv --python 3.11 .venv
source .venv/bin/activate
```

### 2. Install RoboSynChallenge

```bash
uv pip install -e . --torch-backend=cu128 --allow-insecure-host pyp.open3dv.site:2345
```

On Python 3.11 this installs `embodichain==0.3.3`, `dexsim-engine==0.6.0` (Python package `dexsim`) and `lerobot==0.4.4`. Follow the policy tutorials for their separate training environments.

The root uv lock excludes native Windows targets. DexSim 0.6.0 requires
NumPy 1.x on Windows, while the SDK pins OpenCV wheels that require NumPy
2.x. Use the Linux setup above for this release.

## Runtime dependencies

On minimal Ubuntu images, install `libusb-1.0-0` if importing Open3D fails
with a missing `libusb-1.0.so.0`. Check the actual SDK entry point before
starting a collection job:

```bash
python -m scripts.run_env --help
```

Headless mode still requires a working CUDA driver for DexSim physics.
The first run may download assets from `DexForceAI/embodichain_data`.
Allow the SDK to finish checking and extracting them before going offline.

## Verify installation

### 1. Verify-Embodichain

```bash
python -c "from importlib.metadata import version; print(version('embodichain'), version('dexsim-engine'))"
```
You should see `0.3.3` and `0.6.0`.

### 2 Verify-RoboSynChallenge

```bash
python -c "import robosynchallenge; print('robosynchallenge', robosynchallenge.__version__)"
```
You should see version strings for this package with no import errors.

You can also execute the following script to verify that the data acquisition function is working properly:
```bash
cd /path/to/RoboSynChallenge_ws/RoboSynChallenge
bash launch/run_task.sh click_bell random 2_1 --max_episodes 1
```
If the installation is successful, the script will start the simulation environment and display the UI of the click_bell environment. Simultaneously, it will collect one episode of data in lerobot format (version 2.1) and save it to `/path/to/RoboSynChallenge/lerobot_dataset/click_bell/`.

The data storage directory can be modified under the corresponding task and the corresponding gym_config settings. For example, the path to the gym_config file for the click_bell task and adding domain randomization is: `/path/to/RoboSynChallenge/configs/click_bell/random/gym_config.json`
