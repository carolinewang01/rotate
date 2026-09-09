# ROTATE: Regret-driven Open-ended Training for Ad Hoc Teamwork
<!-- badges -->
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)
[![arXiv](https://img.shields.io/badge/arXiv-2505.23686-b31b1b.svg)](https://arxiv.org/abs/2505.23686)

<!-- image of ROTATE method -->
<p align="center"><img src="assets/rotate_method.png" width="900"></p>

This is the official repository for the paper "ROTATE: Regret-driven Open-ended Training for Ad Hoc Teamwork".

> **Note:** This repository exists only to reproduce the results in the ROTATE paper and is not actively maintained. If you want to use the algorithms, environments, teammates, or training infrastructure for your own research, please use our [JaxAHT](https://github.com/LARG/jax-aht) codebase instead, which builds on this code and is meant for general use.

**Updates 9/8/26:** the ROTATE algorithm, experiment launchers, and published results have been updated, and every figure and table in the paper can be regenerated from the released runs. See [docs/CHANGELOG.md](docs/CHANGELOG.md) for what changed and [docs/reproducibility.md](docs/reproducibility.md) for the figure-by-figure reproduction guide.

If you find this project useful, please cite the paper:
```bibtex
@misc{wang2025rotate,
  title={ROTATE: Regret-driven Open-ended Training for Ad Hoc Teamwork},
  author={Caroline Wang, Arrasy Rahman, Jiaxun Cui, Yoonchang Sung, Peter Stone},
  archivePrefix={arXiv},
  primaryClass={cs.AI},
  url = {http://arxiv.org/abs/2505.23686},
  eprint={2505.23686},
  year={2025}
}
```

<br />

##  Table of Contents
- [🚀 Installation Guide](#-installation-guide)
- [▶️ Getting Started: Reproducing ROTATE Results](#️-getting-started-reproducing-rotate-results)
  - [🔬 Running Experiments](#-running-experiments)
  - [📊 Generating Figures](#-generating-figures)
- [📝 Code Overview](#-code-overview)
  - [🎨 Code Style](#-code-style)
  - [✔️ Code Assumptions](#️-code-assumptions)
- [🗺️ Project Structure](#️-project-structure)
  - [💡Algorithm Implementations](#-algorithm-implementations)
    - [Running an Algorithm on a Task](#running-an-algorithm-on-a-task)
    - [Logging](#-logging)
  - [🤖Agents](#-agents)
  - [🧑‍🤝‍🧑 MARL (IPPO)](#-marl-ippo)
  - [🌳 Environments](#-environments)
    - [Jumanji (LBF)](#jumanji-lbf)
    - [Overcooked-v2](#overcooked-v2)
- [📄 License](#-license)
- [🔗 See Also](#-see-also)

## 🚀 Installation Guide

Follow the instructions at [docs/install_instructions.md](docs/install_instructions.md) to install the necessary libraries. All commands below are run from the repository root with `PYTHONPATH=$PWD`.

Evaluating trained agents against the heldout evaluation set (referred to as $\Pi^\text{eval}$ in the paper) requires the evaluation agents, and reproducing the plots from the paper requires the evaluated paper runs. Both are fetched from the Hugging Face dataset [`carolinewang01/rotate`](https://huggingface.co/datasets/carolinewang01/rotate):
```bash
python scripts/download_results.py
```

## ▶️ Getting Started: Reproducing ROTATE Results

`docs/reproducibility.md` maps every figure and table in the paper to its training launcher, evaluation, visualization command, and output path. The short version:

### 🔬 Running Experiments

Every experiment group in the paper has a launcher in `scripts/`, configured through environment variables and documented in `scripts/README.md`. For example,
```bash
bash scripts/run_core.sh                                # all methods on all six tasks
METHODS="rotate comedi" TASKS="lbf" bash scripts/run_core.sh
DRY_RUN=1 bash scripts/run_ablations.sh                 # print the commands without running them
```
The launchers wrap the four entry points (`open_ended_training/run.py`, `teammate_generation/run.py`, `ego_agent_training/run.py`, `marl/run.py`); see [Running an Algorithm on a Task](#running-an-algorithm-on-a-task) for the direct form.

### 📊 Generating Figures

With the paper runs downloaded, `bash vis/make_paper_plots.sh` regenerates the paper figures and tables under `results/figures` and `results/tables`. A GPU is required, because the visualization scripts restore checkpoints.

## 📝 Code Overview

### 🎨 Code Style
JaxMARL follows a single-script training paradigm, which enables jit-compiling the entire RL training loop and makes it simple for researchers to modify algorithms.
We follow a similar paradigm, but use agent and population interfaces, along with some common utility functions to avoid code duplication.

### ✔️ Code Assumptions
The code makes the following assumptions:
- Agent policies are assumed to handle "done" signals and reset internally.
- Environments are assumed to "auto-reset", i.e. when the episode is done, the step function should check for this and reset the environment if needed.

## 🗺️ Project Structure

- `agents/`: Agent implementations (heuristic agents for LBF and Overcooked, actor-critic architectures, population and agent interfaces).
- `common/`: Shared utilities and common code.
- `docs/`: `reproducibility.md`, the figure-by-figure reproduction guide.
- `ego_agent_training/`: Ego agent learning against a fixed population (PPO).
- `envs/`: Environment implementations and wrappers (`lbf/`, `overcooked_v1/`, `toy_games/`).
- `evaluation/`: Heldout, n-agent, cross-play, and human proxy evaluation, with their configs.
- `marl/`: MARL algorithms (IPPO).
- `open_ended_training/`: Open-ended AHT methods (ROTATE and its variants, PAIRED, Minimax Return, COLE).
- `scripts/`: Experiment launchers, the results download script, and analysis tooling (`belief_model/`, `convention_analysis/`, `population_diversity/`, `manage_configs/`).
- `teammate_generation/`: Two-stage teammate generation methods (BRDiv, FCP, CoMeDi).
- `tests/`: Test scripts used during development.
- `vis/`: Code to generate the plots and tables shown in the paper (`appendix_figures/` for the appendix).

### 💡Algorithm Implementations

The algorithms in this codebase are divided into four categories, and each is stored in its own directory:
- MARL algorithms, located at `marl/`
- AHT (Ad Hoc Teamwork) algorithms
    - Ego agent training methods, located at `ego_agent_training/`
    - Two-stage teammate generation methods, located at `teammate_generation/`
    - Open-ended AHT methods, located at `open_ended_training/`

Note that algorithms from the `marl/` and `ego_agent_training/` categories are called as subroutines in the other two categories.
For example:
- FCP uses the `marl/ippo` implementation as the teammate generation subroutine.
- Two-stage teammate generation methods use `ego_agent_training/ppo_ego.py` as the ego agent training routine.

#### Running an Algorithm on a Task

Within each directory, there is a `run.py` which serves as the entry point for
all algorithms implemented within the directory.

We use Hydra to manage algorithm and task configurations.
In each directory above, there is a `configs/` directory with the
following subdirectories:
- `configs/algorithm/`: Contains algorithm configs, for each algorithm and task combination.
- `configs/hydra/`: Contains Hydra settings.
- `configs/task/`: Contains environment configs necessary to specify a task.

Given an algorithm and task, Hydra retrieves the appropriate configs from the subdirectories above
and merges them into the **master config** found in `configs/base_config_<method_type>.yaml` (e.g., `teammate_generation/configs/base_config_teammate.yaml`).
The algorithm and task may be manually specified by modifying the master config, or by using
Hydra's command line argument support.

For example, the following commands run Fictitious Co-Play and ROTATE on the Level-Based Foraging (LBF) task with three seeds and a heldout evaluation at the end:
```bash
python teammate_generation/run.py task=lbf algorithm=fcp/lbf label=paper algorithm.NUM_SEEDS=3 run_heldout_eval=true
python open_ended_training/run.py task=lbf algorithm=rotate/lbf label=paper algorithm.NUM_SEEDS=3 run_heldout_eval=true
```

#### Logging

Results are written to a local `results/<task>/<algorithm>/<label>/<timestamp>/` directory, as specified within the `configs/hydra/hydra_simple.yaml` file for each method type, and to the Weights & Biases (wandb) project specified in the master config.
Please see the [wandb documentation](https://docs.wandb.ai/) for general information about wandb. The wandb entity is read from the `WANDB_ENTITY` environment variable; pass `logger.mode=disabled` to run without wandb.

Logging settings in each master config (`logger` and `local_logger`) control what is written to wandb and to disk.

#### Running the Human Proxy Evaluations

`bash scripts/run_human_proxy.sh` evaluates the ego agents listed in `evaluation/configs/human_proxy_eval.yaml` on all five Overcooked layouts and builds the table with `vis/human_proxy_table.py`; a single layout is `python evaluation/run.py --config-name human_proxy_eval task=overcooked-v1/cramped_room`.

### 🤖 Agents

The `agents/` directory contains:
- Heuristic agents for Overcooked and LBF environments.
- Various actor-critic architectures (MLP and S5).
- Population and agent interfaces for RL agents.

You can test Overcooked heuristic agents by running, `python tests/test_overcooked_agents.py`,
and the LBF heuristic agents by running, `python tests/test_lbf_agents.py`.

### 🧑‍🤝‍🧑 MARL (IPPO)
The `marl/` directory stores our IPPO implementation.
To run it with wandb logging and using the configs, run:
```bash
python marl/run.py task=lbf algorithm=ippo/lbf
```
Results are logged via wandb, but can also be viewed locally in the `results/` directory.

### 🌳 Environments
#### Jumanji (LBF)
The wrapper for the Jumanji LBF environment is stored in the `envs/` directory, at `envs/jumanji_jaxmarl_wrapper.py` (LBF-specific wrappers in `envs/lbf/`). A corresponding test script is stored at `tests/test_jumanji_jaxmarl_wrapper.py`. Partially observable (`lbf-fov-2`, `lbf-fov-2-grounded`) and four-agent (`lbf_2ego_2tm`) variants are defined in the task configs.

#### Overcooked-v2
We made some modifications to the JaxMARL Overcooked environment to improve the functionality and ensure environments are solvable.

- **Initialization randomization**: In JaxMARL, setting `random_reset` leads to random initial agent positions and randomized initial object states (e.g. a pot might be initialized with onions already in it, agents might be initialized holding plates, etc.). We separate this functionality into two arguments, `random_reset` and `random_obj_state`, where `random_reset` only controls the initial positions of the two agents.
- **Agent initial positions**: In a map with disconnected components, spawning both agents in the same component makes the task impossible to solve. The Overcooked-v2 environment initializes agents such that one is always spawned on each side of the map.

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🔗 See Also
This project was inspired by the following Jax-based RL repositories. Please check them out!
- [JaxMARL](https://github.com/FLAIROx/JaxMARL): a library with Jax-based MARL algorithms and environments
- [Jumanji](https://github.com/instadeepai/jumanji): a library with Jax implementations of several MARL environments
- [Minimax](https://github.com/facebookresearch/minimax): a library with Jax implementations of single-agent UED algorithms
