'''Download (or delete) the best-response checkpoints used by the heldout XP matrix.

Fetches the runs referenced by evaluation/configs/global_heldout_xp_br.yaml from the
HuggingFace dataset `jaxaht/eval-teammates-br` into `heldout_br/`, mirroring the
dataset layout so a config path is just
`heldout_br/<env_dir>/<run_name>/<timestamp>/ego_train_run`.

Each task is ~3.5 GB and the whole dataset is ~74 GB, so do one task at a time and
`--cleanup` when done:

    python scripts/download_heldout_br.py --task lbf
    python scripts/download_heldout_br.py --task lbf --cleanup
'''
import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

HF_DATASET = "jaxaht/eval-teammates-br"
LOCAL_ROOT = "heldout_br"

# Task name (as used by this codebase's configs) -> directory inside the HF dataset.
TASK_TO_HF_DIR = {
    "lbf": "lbf_7x7_nolevels",
    "overcooked-v1/cramped_room": "overcooked_v1_cramped_room",
    "overcooked-v1/asymm_advantages": "overcooked_v1_asymm_advantages",
    "overcooked-v1/counter_circuit": "overcooked_v1_counter_circuit",
    "overcooked-v1/coord_ring": "overcooked_v1_coord_ring",
    "overcooked-v1/forced_coord": "overcooked_v1_forced_coord",
}

# The dataset also holds BRs for teammates outside this codebase's heldout set, so only
# the runs referenced by global_heldout_xp_br.yaml are fetched. LBF's BRDiv BRs are not
# here: they are the confederates' co-trained BRs and already live in eval_teammates/.
RUNS_PER_TASK = {
    "lbf": [
        "ippo_mlp_0_serious",
        "ippo_mlp_s2c0_serious",
        "seq_agent_lexi_serious",
        "seq_agent_rlexi_serious",
        "seq_agent_col_serious",
        "seq_agent_rcol_serious",
        "seq_agent_nearest_long_6e7",
        "seq_agent_farthest_long_6e7",
    ],
    "overcooked-v1/cramped_room": [
        "cramped_room_ippo_mlp_0_serious",
        "cramped_room_ippo_mlp_1_serious",
        "cramped_room_ippo_mlp_2_serious",
        "cramped_room_brdiv_conf_0_serious",
        "cramped_room_brdiv_conf_1_serious",
        "cramped_room_independent_agent_0_4_serious",
        "cramped_room_independent_agent_0_serious",
        "cramped_room_onion_agent_0_1_serious",
        "cramped_room_plate_agent_0_1_serious",
    ],
    "overcooked-v1/asymm_advantages": [
        "asymm_advantages_ippo_mlp_0_serious",
        "asymm_advantages_ippo_mlp_1_serious",
        "asymm_advantages_ippo_mlp_2_serious",
        "asymm_advantages_brdiv_conf_0_serious",
        "asymm_advantages_brdiv_conf_1_serious",
        "asymm_advantages_brdiv_conf_2_serious",
        "asymm_advantages_independent_agent_0_serious",
        "asymm_advantages_onion_agent_0_serious",
        "asymm_advantages_plate_agent_0_serious",
    ],
    "overcooked-v1/counter_circuit": [
        "counter_circuit_ippo_mlp_cc_0_serious",
        "counter_circuit_ippo_mlp_cc_1_serious",
        "counter_circuit_ippo_mlp_cc_2_serious",
        "counter_circuit_ippo_mlp_pass_0_serious",
        "counter_circuit_ippo_mlp_pass_1_serious",
        "counter_circuit_ippo_mlp_pass_2_serious",
        "counter_circuit_independent_agent_0_serious",
        "counter_circuit_onion_agent_0_serious",
        "counter_circuit_plate_agent_0_serious",
        "counter_circuit_onion_agent_0_9_serious",
        "counter_circuit_plate_agent_0_9_serious",
    ],
    "overcooked-v1/coord_ring": [
        "coord_ring_ippo_mlp_1_serious",
        "coord_ring_ippo_mlp_2_serious",
        "coord_ring_ippo_mlp_3_serious",
        "coord_ring_brdiv_conf1_1_serious",
        "coord_ring_brdiv_conf1_2_serious",
        "coord_ring_brdiv_conf2_0_serious",
        "coord_ring_independent_agent_0_serious",
        "coord_ring_onion_agent_0_serious",
        "coord_ring_plate_agent_0_serious",
    ],
    "overcooked-v1/forced_coord": [
        "forced_coord_ippo_mlp_0_serious",
        "forced_coord_ippo_mlp_1_serious",
        "forced_coord_ippo_mlp_2_serious",
        "forced_coord_brdiv_conf1_0_serious",
        "forced_coord_brdiv_conf1_2_serious",
        "forced_coord_brdiv_conf2_1_serious",
        "forced_coord_brdiv_conf3_0_serious",
        "forced_coord_brdiv_conf3_2_serious",
        "forced_coord_independent_agent_0_6_serious",
    ],
}


def download_task(task: str, root: Path) -> None:
    hf_dir = TASK_TO_HF_DIR[task]
    patterns = [f"{hf_dir}/{run}/**" for run in RUNS_PER_TASK[task]]
    print(f"Downloading {len(patterns)} BR runs for '{task}' -> {root / hf_dir}")
    snapshot_download(
        repo_id=HF_DATASET,
        repo_type="dataset",
        allow_patterns=patterns,
        local_dir=str(root),
    )
    print(f"Done. Disk usage under {root / hf_dir}:")
    total = sum(f.stat().st_size for f in (root / hf_dir).rglob("*") if f.is_file())
    print(f"  {total / 1e9:.2f} GB")


def cleanup_task(task: str, root: Path) -> None:
    target = root / TASK_TO_HF_DIR[task]
    if target.exists():
        shutil.rmtree(target)
        print(f"Removed {target}")
    else:
        print(f"Nothing to remove at {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=sorted(TASK_TO_HF_DIR),
                        help="Task whose BR checkpoints to download/remove.")
    parser.add_argument("--root", default=LOCAL_ROOT,
                        help=f"Local root directory (default: {LOCAL_ROOT}).")
    parser.add_argument("--cleanup", action="store_true",
                        help="Delete the task's checkpoints instead of downloading them.")
    args = parser.parse_args()

    root = Path(args.root)
    if args.cleanup:
        cleanup_task(args.task, root)
    else:
        download_task(args.task, root)
