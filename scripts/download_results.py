'''Download the paper results from the HuggingFace dataset `carolinewang01/rotate`.

The dataset mirrors this repo's layout:

    results/<task>/<method>/paper/<timestamp>/   heldout_eval_metrics/, .hydra/, run.log and
                                                 pruned final checkpoints (saved_train_run/ or
                                                 ego_train_run/) for the core methods
    results/<task>/best_heldout_returns.json     normalization bounds used by vis/
    eval_teammates/                              the heldout evaluation teammates

By default everything is placed under the repo root, which is where `vis/plot_globals.py`
and the evaluation configs look for it. `--dest <dir>` downloads elsewhere; then point the
plotting scripts at it with `AHT_RESULTS_DIR=<dir>/results`.

    python scripts/download_results.py                    # everything (~2.7 GB)
    python scripts/download_results.py --no-checkpoints   # metrics + eval teammates only
    python scripts/download_results.py --task lbf         # one task's results + eval teammates
'''
import argparse
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

from huggingface_hub import snapshot_download

HF_DATASET = "carolinewang01/rotate"
CHECKPOINT_DIRS = ("saved_train_run", "ego_train_run")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dest", default=str(REPO_ROOT),
                        help="directory that will receive results/ and eval_teammates/ (default: repo root)")
    parser.add_argument("--task", action="append", default=None,
                        help="only fetch results for this task (repeatable), e.g. lbf, overcooked-v1/cramped_room")
    parser.add_argument("--no-checkpoints", action="store_true", help="skip saved_train_run/ and ego_train_run/")
    parser.add_argument("--no-eval-teammates", action="store_true", help="skip eval_teammates/")
    args = parser.parse_args()

    allow = []
    if args.task:
        allow += [f"results/{t.strip('/')}/**" for t in args.task]
    else:
        allow.append("results/**")
    if not args.no_eval_teammates:
        allow.append("eval_teammates/**")
    ignore = [f"**/{d}/**" for d in CHECKPOINT_DIRS] if args.no_checkpoints else None

    dest = Path(args.dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HF_DATASET} -> {dest}")
    snapshot_download(
        repo_id=HF_DATASET,
        repo_type="dataset",
        local_dir=str(dest),
        allow_patterns=allow,
        ignore_patterns=ignore,
    )
    print("Done.")


if __name__ == "__main__":
    main()
