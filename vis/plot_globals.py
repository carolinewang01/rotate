"""Shared constants for the vis/ scripts: result paths, task metadata, plot styling.

Results are read from RESULTS_DIR (env var AHT_RESULTS_DIR, default <repo>/results).
The paper's runs are on the Hugging Face dataset carolinewang01/rotate and are placed
there by scripts/download_results.py, in the same layout that training writes:

    results/<task>/<method>/<label>/<timestamp>/
        heldout_eval_metrics/   heldout evaluation output (used by every plot)
        saved_train_run/        checkpoints (only for runs that need them downstream)

Method keys below are run subpaths relative to results/<task>/, e.g. "rotate/paper".
The most recent timestamped run under a subpath is used. A tuple of subpaths is
concatenated along the seed axis and aggregated as one method (see vis/process_data.py).
"""
import os
import jax
import omegaconf
from evaluation.heldout_evaluator import load_heldout_set
from envs import make_env

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Absolute by default: caches, best_heldout_returns.json and load_train_run must all
# resolve against the same results tree regardless of the working directory.
RESULTS_DIR = os.environ.get("AHT_RESULTS_DIR", os.path.join(_PROJECT_ROOT, "results"))

LABEL = "paper"  # label= used by the scripts/run_*.sh launchers


def latest_run_dir(*parts):
    """Newest timestamped run directory under RESULTS_DIR/<parts...>, or the joined
    path itself if it has no timestamped subdirectories (or does not exist yet)."""
    parent = os.path.join(RESULTS_DIR, *parts)
    if not os.path.isdir(parent):
        return parent
    runs = sorted(d for d in os.listdir(parent) if os.path.isdir(os.path.join(parent, d)))
    return os.path.join(parent, runs[-1]) if runs else parent



def wandb_run_path(run_dir):
    """`[entity/]project/run_id` for the wandb API, from the run's own hydra config and
    wandb/latest-run symlink. Returns None if the run was not logged to wandb."""
    link = os.path.join(run_dir, "wandb", "latest-run")
    if not os.path.islink(link):
        return None
    run_id = os.readlink(link).rsplit("-", 1)[-1]
    cfg = omegaconf.OmegaConf.load(os.path.join(run_dir, ".hydra", "config.yaml"))
    logger = omegaconf.OmegaConf.to_container(cfg.logger, resolve=True)
    parts = [logger.get("entity"), logger["project"], run_id]
    return "/".join(str(x) for x in parts if x)

# --- Task metadata ------------------------------------------------------------------

TASK_TO_ENV_NAME = {
    "lbf": "lbf",
    "lbf-fov-2": "lbf-fov-2",
    "lbf_2ego_2tm": "lbf_2ego_2tm",
    "overcooked-v1/cramped_room": "overcooked-v1",
    "overcooked-v1/asymm_advantages": "overcooked-v1",
    "overcooked-v1/forced_coord": "overcooked-v1",
    "overcooked-v1/counter_circuit": "overcooked-v1",
    "overcooked-v1/coord_ring": "overcooked-v1",
}

TASK_TO_PLOT_TITLE = {
    "lbf": "Level-Based Foraging",
    "lbf-fov-2": "Level-Based Foraging (FOV 2)",
    "lbf_2ego_2tm": "Level-Based Foraging (2 ego, 2 teammates)",
    "overcooked-v1/cramped_room": "Cramped Room (Overcooked)",
    "overcooked-v1/asymm_advantages": "Asymmetric Advantages (Overcooked)",
    "overcooked-v1/forced_coord": "Forced Coordination (Overcooked)",
    "overcooked-v1/counter_circuit": "Counter Circuit (Overcooked)",
    "overcooked-v1/coord_ring": "Coordination Ring (Overcooked)",
}

TASK_TO_AXIS_DISPLAY_NAME = {
    "lbf": "LBF",
    "lbf-fov-2": "LBF (FOV 2)",
    "overcooked-v1/cramped_room": "CR",
    "overcooked-v1/asymm_advantages": "AA",
    "overcooked-v1/forced_coord": "FC",
    "overcooked-v1/counter_circuit": "CC",
    "overcooked-v1/coord_ring": "CoR",
}

TASK_TO_METRIC_NAME = {
    "lbf": "percent_eaten",
    "lbf-fov-2": "percent_eaten",
    "lbf_2ego_2tm": "percent_eaten",
    "overcooked-v1/cramped_room": "base_return",
    "overcooked-v1/asymm_advantages": "base_return",
    "overcooked-v1/forced_coord": "base_return",
    "overcooked-v1/counter_circuit": "base_return",
    "overcooked-v1/coord_ring": "base_return",
}

PAPER_TASKS = [
    "lbf",
    "overcooked-v1/cramped_room",
    "overcooked-v1/asymm_advantages",
    "overcooked-v1/counter_circuit",
    "overcooked-v1/coord_ring",
    "overcooked-v1/forced_coord",
]

# --- Core comparison (scripts/run_core.sh) ------------------------------------------
# value = (method_type, display_name). method_type "open_ended" means the heldout
# metrics carry an open-ended-iteration axis and the final iteration is used.

OUR_METHOD = {
    f"rotate/{LABEL}": ("open_ended", "ROTATE"),
}

OE_BASELINES = {
    f"open_ended_minimax/{LABEL}": ("open_ended", "Minimax"),
    # COLE evaluates one final agent per seed, so its metrics have no iteration axis.
    f"cole/{LABEL}": ("teammate_generation", "COLE"),
}

TEAMMATE_GEN_BASELINES = {
    f"paired/{LABEL}": ("teammate_generation", "PAIRED"),
    f"fcp/{LABEL}": ("teammate_generation", "FCP"),
    f"brdiv/{LABEL}": ("teammate_generation", "BRDiv"),
    f"comedi/{LABEL}": ("teammate_generation", "CoMeDi"),
}

# --- Ablations (scripts/run_ablations.sh) -------------------------------------------

ABLATIONS_STATE_VS_TRAJ = {
    f"rotate/{LABEL}": ("open_ended", r"ROTATE (per-state, $\lambda$-weighted)"),
    f"rotate/{LABEL}:treg": ("open_ended", r"ROTATE (per-traj, $\lambda=0$)"),
    f"rotate/{LABEL}:treg_lambda": ("open_ended", r"ROTATE (per-traj, $\lambda$-weighted)"),
}

ABLATIONS_POP = {
    f"ppo_ego_s5/{LABEL}": ("teammate_generation", "PPO on ROTATE pop"),
    f"rotate_without_pop/{LABEL}": ("open_ended", "ROTATE w/o population"),
}

SUPPLEMENTAL = {
    f"rotate_with_mixed_play/{LABEL}": ("open_ended", "ROTATE+CoMeDi MP"),
}

# ROTATE variants shown on the learning-curve figure (vis/heldout_curves.py).
ROTATE_VARS = {
    f"rotate/{LABEL}:treg": ("open_ended", r"ROTATE (per-traj, $\lambda=0$)"),
    f"rotate/{LABEL}:treg_lambda": ("open_ended", r"ROTATE (per-traj, $\lambda>0$)"),
    f"rotate_with_mixed_play/{LABEL}": ("open_ended", "ROTATE+CoMeDi MP"),
    f"rotate_without_pop/{LABEL}": ("open_ended", "ROTATE w/o population"),
}

# --- Lambda sensitivity (scripts/run_lambda_sweep.sh) --------------------------------
# task -> sweep parent directory; subdirectories are named lambda1-X_lambda2-Y and the
# most recent run in each is used (vis/plot_returns_heatmap.py).
LAMBDA_SWEEP_LABEL = "gae_ps_regret_ts_weighted_lambda_sweep"
BENCHMARK_LAMBDA_SWEEP_PATHS = {
    task: os.path.join(RESULTS_DIR, task, "rotate", LAMBDA_SWEEP_LABEL) for task in PAPER_TASKS
}

# --- Sabotage game (vis/plot_sabotage_heatmap.py, vis/plot_sabotage_histogram.py) ------
# saved_train_run is appended at load time.
SABOTAGE_BASE_PATH = os.path.join(RESULTS_DIR, "simple_sabotage", "rotate")

# regime -> sweep parent directory, same lambda1-X_lambda2-Y layout as above.
SABOTAGE_LAMBDA_SWEEP_PATHS = {
    "ROTATE (per-state)": os.path.join(SABOTAGE_BASE_PATH, LAMBDA_SWEEP_LABEL),
    "ROTATE (per-traj)": os.path.join(SABOTAGE_BASE_PATH, "traj_regret_lambda_sweep"),
}

# Histogram of teammate sabotage: one representative run per regime.
SABOTAGE_HIST_PATHS = {
    "ROTATE": latest_run_dir("simple_sabotage", "rotate", LAMBDA_SWEEP_LABEL, "lambda1-2_lambda2-2"),
    "ROTATE (per-traj)": latest_run_dir("simple_sabotage", "rotate", "traj_regret_lambda_sweep", "lambda1-0_lambda2-0"),
}

# --- Partially observable LBF (scripts/run_partial_obs.sh) ---------------------------
# task -> {display_name: (method_type, run_dir)}; full run dirs (vis/single_task_table.py).
PARTIAL_OBS_PATHS = {
    "lbf-fov-2": {
        "ROTATE (recurrent)": ("open_ended", latest_run_dir("lbf-fov-2", "rotate", LABEL)),
        "ROTATE (grounded belief)": ("open_ended", latest_run_dir("lbf-fov-2-grounded", "rotate", LABEL)),
        "CoMeDi (recurrent)": ("teammate_generation", latest_run_dir("lbf-fov-2", "comedi", LABEL)),
    },
}

# --- N-agent LBF, 2 ego agents + 2 teammates (scripts/run_nagent.sh) -----------------
NAGENT_PATHS = {
    "lbf_2ego_2tm": {
        "ROTATE": ("open_ended", latest_run_dir("lbf_2ego_2tm", "rotate", LABEL)),
        "CoMeDi": ("teammate_generation", latest_run_dir("lbf_2ego_2tm", "comedi", LABEL)),
    },
}

# --- Eval set, caches, styling -----------------------------------------------------

GLOBAL_HELDOUT_CONFIG = omegaconf.OmegaConf.load(
    os.path.join(_PROJECT_ROOT, "evaluation", "configs", "global_heldout_settings.yaml"))
CACHE_FILENAME = "cached_summary_metrics.pkl"
HELDOUT_CURVES_CACHE_FILENAME = "cached_heldout_curves.pkl"
TITLE_FONTSIZE = 20
AXIS_LABEL_FONTSIZE = 18
LEGEND_FONTSIZE = 14


def get_heldout_agents(task_name, task_config_path):
    rng = jax.random.PRNGKey(0)
    heldout_cfg = GLOBAL_HELDOUT_CONFIG["heldout_set"][task_name]
    env_config = omegaconf.OmegaConf.load(task_config_path)
    env_name = env_config["ENV_NAME"]
    env_kwargs = env_config["ENV_KWARGS"]

    env = make_env(env_name, env_kwargs)
    heldout_agents = load_heldout_set(heldout_cfg, env, task_name, env_kwargs, rng)

    return heldout_agents
