# Population Diversity CLI. Runs rollouts, computes PD, writes heatmap + PCA + features.csv + pd.json.
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from envs import make_env
from envs.log_wrapper import LogWrapper

from scripts.population_diversity.pd_events import (
    LBF_FEATURE_NAMES,
    OVERCOOKED_FEATURE_NAMES,
)
from scripts.population_diversity.pd_plots import (
    population_diversity,
    pca_2d,
    save_pca_plot,
    save_cosine_heatmap,
)
from scripts.population_diversity.pd_rollouts import (
    LBFEpisodeCounts,
    lbf_episode_to_vector,
    lbf_step_update,
    build_lbf_agents,
    rollout_two_policy,
    rollout_simple_self_play,
    OvercookedEpisodeCounts,
    overcooked_episode_to_vector,
    overcooked_step_update,
    build_overcooked_agents,
    load_full_heldout_for_pd,
    load_brs_for_pd,
    load_rotate_teammates_for_pd,
    _idx_suffix,
)

log = logging.getLogger("compute_pd")

@dataclass
class EnvConfig:
    name: str
    score_norm: float
    length_norm: float
    feature_names: List[str]
    build_env: Callable
    build_agents: Callable
    rollout: Callable                            # self-play rollout (legacy)
    to_vector: Callable[[Any, float, float], np.ndarray] = field(default=lambda *_: np.zeros(1))
    rollout_two_policy: Callable = field(default=lambda *args, **kwargs: [])  # BR-paired rollout


# THIS repo has a single LBF task, `lbf`, whose defaults (grid_size=7, num_food=3,
# force_coop=True, num_agents=2, ROLLOUT_LENGTH=128) match jax-aht's
# "lbf_7x7_nolevels". make_env("lbf", {}) is the canonical construction here.
LBF_VARIANTS = {
    "lbf": dict(grid_size=7, num_food=3, num_fruits=3),
}


def env_config_for_lbf(variant: str = "lbf") -> EnvConfig:
    if variant not in LBF_VARIANTS:
        raise ValueError(f"unknown lbf variant {variant!r}; expected one of {list(LBF_VARIANTS)}")
    cfg = LBF_VARIANTS[variant]

    def _build_env():
        # Empty kwargs -> this repo's LBF defaults (grid 7, 3 food, force_coop).
        env_kwargs = {}
        env = make_env("lbf", env_kwargs)
        env = LogWrapper(env)
        return env, env_kwargs

    def _build_agents(env, env_kwargs):
        agents = build_lbf_agents(grid_size=cfg["grid_size"], num_fruits=cfg["num_fruits"])
        return agents, None

    def _rollout(env, policy, layout, num_eps, seed, params=None):
        return rollout_simple_self_play(
            env, policy, num_eps, seed, LBFEpisodeCounts, lbf_step_update, max_steps=128, params=params,
        )

    def _rollout_two_policy(env, policy_a, params_a, policy_b, params_b, layout, num_eps, seed):
        return rollout_two_policy(
            env, policy_a, params_a, policy_b, params_b,
            num_eps, seed, LBFEpisodeCounts, lbf_step_update, max_steps=128,
        )

    return EnvConfig(
        name="lbf",
        score_norm=1.0,
        length_norm=128.0,
        feature_names=LBF_FEATURE_NAMES,
        build_env=_build_env,
        build_agents=_build_agents,
        rollout=_rollout,
        rollout_two_policy=_rollout_two_policy,
        to_vector=lbf_episode_to_vector,
    )



def env_config_for_overcooked(layout_name: str = "cramped_room") -> EnvConfig:
    from envs.overcooked_v1.augmented_layouts import augmented_layouts

    layout = augmented_layouts[layout_name]

    def _build_env():
        env_kwargs = {
            "layout": layout_name,
            "random_obj_state": True,
            "do_reward_shaping": True,
            "reward_shaping_params": {
                "PLACEMENT_IN_POT_REW": 0.5,
                "PLATE_PICKUP_REWARD": 0.1,
                "SOUP_PICKUP_REWARD": 1.0,
                "ONION_PICKUP_REWARD": 0.1,
                "COUNTER_PICKUP_REWARD": 0.0,
                "COUNTER_DROP_REWARD": 0.0,
            },
        }
        env = make_env("overcooked-v1", env_kwargs)
        env = LogWrapper(env)
        return env, env_kwargs

    def _build_agents(env, env_kwargs):
        agents = build_overcooked_agents(layout=layout)
        return agents, None

    def _rollout(env, policy, layout_obj, num_eps, seed, params=None):
        return rollout_simple_self_play(
            env, policy, num_eps, seed, OvercookedEpisodeCounts, overcooked_step_update, max_steps=400, params=params,
        )

    def _rollout_two_policy(env, policy_a, params_a, policy_b, params_b, layout_obj, num_eps, seed):
        return rollout_two_policy(
            env, policy_a, params_a, policy_b, params_b,
            num_eps, seed, OvercookedEpisodeCounts, overcooked_step_update, max_steps=400,
        )

    return EnvConfig(
        name=f"overcooked-{layout_name}",
        score_norm=200.0,
        length_norm=400.0,
        feature_names=OVERCOOKED_FEATURE_NAMES,
        build_env=_build_env,
        build_agents=_build_agents,
        rollout=_rollout,
        rollout_two_policy=_rollout_two_policy,
        to_vector=overcooked_episode_to_vector,
    )



def compute_pd_for_env(
    env_cfg: EnvConfig,
    num_episodes: int,
    seed: int,
    output_dir: Path,
    full_heldout: bool = False,
    heldout_yaml_key: str | None = None,
    task_name: str | None = None,
    br_paired: bool = False,
    br_root: Path | None = None,
    rotate_teammates: bool = False,
    rotate_config: str | None = None,
    rotate_key: str = "lbf",
    rotate_limit: int | None = None,
    rotate_pair_br: bool = False,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)

    env, env_kwargs = env_cfg.build_env()

    if rotate_teammates:
        # (b) ROTATE-generated teammates loaded from a heldout_xp-style yaml via the
        # open_ended custom_loader. Characterize each teammate (attributed to agent_1);
        # optionally pair each with its co-trained BR (BR=agent_0) instead of self-play.
        if rotate_config is None:
            raise ValueError("rotate_teammates requires rotate_config")
        log.info("loading ROTATE teammates from %s (key=%s, limit=%s)",
                 rotate_config, rotate_key, rotate_limit)
        loaded = load_rotate_teammates_for_pd(
            env, env_kwargs, task_name or "lbf", rotate_config, rotate_key, seed,
            limit=rotate_limit, which="conf",
        )
        agents = {label: (entry[0], entry[1]) for label, entry in loaded.items()}
        log.info("loaded %d ROTATE teammates", len(agents))
        layout = None
        rotate_brs: Dict[str, Tuple[Any, Any]] = {}
        if rotate_pair_br:
            loaded_br = load_rotate_teammates_for_pd(
                env, env_kwargs, task_name or "lbf", rotate_config, rotate_key, seed,
                limit=rotate_limit, which="br",
            )
            # align teammate <-> BR by their shared '(seed, iter)' idx suffix
            br_by_suffix = {_idx_suffix(lbl): (e[0], e[1]) for lbl, e in loaded_br.items()}
            for label in agents:
                suf = _idx_suffix(label)
                if suf in br_by_suffix:
                    rotate_brs[label] = br_by_suffix[suf]
            log.info("paired %d/%d ROTATE teammates with co-trained BRs",
                     len(rotate_brs), len(agents))
    elif full_heldout:
        if heldout_yaml_key is None or task_name is None:
            raise ValueError("full_heldout requires heldout_yaml_key + task_name")
        log.info("loading full heldout set from yaml key %r for task %r", heldout_yaml_key, task_name)
        heldout = load_full_heldout_for_pd(env, env_kwargs, task_name, heldout_yaml_key, seed)
        log.info("loaded %d agents from heldout_set.%s", len(heldout), heldout_yaml_key)
        agents = {label: (entry[0], entry[1]) for label, entry in heldout.items()}
        # LBF/Overcooked use layout=None.
        layout = None
    else:
        agents_dict, layout = env_cfg.build_agents(env, env_kwargs)
        agents = {name: (policy, None) for name, policy in agents_dict.items()}

    # Load BRs if requested: each teammate is rolled out against its own best
    # response rather than against itself. NOTE: unlike ZSC-Eval, which pairs a
    # partner with its BR and then attributes theta to the BR, we attribute
    # theta to the TEAMMATE (agent_1) -- the goal here is to describe what each
    # teammate itself does, not what its best response does.
    # If a partner's BR is missing on disk, fall back to self-play for THAT
    # partner with a logged warning.
    brs: Dict[str, Tuple[Any, Any]] = {}
    if br_paired:
        if br_root is None:
            raise ValueError("br_paired requires br_root")
        if task_name is None:
            raise ValueError("br_paired requires task_name (e.g. 'lbf/lbf_7x7_nolevels', 'overcooked-v1/counter_circuit')")
        # Derive layout_prefix from task_name for OC-style HF naming
        # (e.g. coord_ring_<name>_<idx>_serious). Strip 'overcooked-v1/' prefix.
        layout_prefix = None
        if task_name.startswith("overcooked-v1/"):
            layout_prefix = task_name.split("/", 1)[1]  # 'coord_ring' etc.
        elif task_name.startswith("lbf/"):
            # LBF dirs may use 'lbf_7x7_nolevels' as a subdir prefix; try it
            layout_prefix = task_name.split("/", 1)[1]
        log.info("loading BRs for %d partners from %s (layout_prefix=%s)",
                 len(agents), br_root, layout_prefix)
        brs = load_brs_for_pd(env, env_kwargs, task_name, br_root, list(agents.keys()),
                               seed, layout_prefix=layout_prefix)
        log.info("loaded %d BRs (%d partners will fall back to self-play)",
                 len(brs), len(agents) - len(brs))

    log.info("computing PD for %s with %d agents x %d episodes (br_paired=%s)",
             env_cfg.name, len(agents), num_episodes, br_paired)

    theta_rows: List[np.ndarray] = []
    agent_names: List[str] = []
    per_agent_records: List[Dict[str, Any]] = []

    rotate_brs = locals().get("rotate_brs", {})
    for agent_name, (policy, params) in agents.items():
        if rotate_teammates and rotate_pair_br and agent_name in rotate_brs:
            # Characterize the ROTATE teammate: teammate=agent_1 (features are
            # attributed to agent_1), its co-trained BR=agent_0.
            br_policy, br_params = rotate_brs[agent_name]
            log.info("  rollouts: %s (paired with co-trained BR)", agent_name)
            ep_counts = env_cfg.rollout_two_policy(
                env, br_policy, br_params, policy, params, layout, num_episodes, seed,
            )
        elif br_paired and agent_name in brs:
            # Same slot assignment as the ROTATE branch above: the teammate being
            # characterized is agent_1, its best response is agent_0.
            log.info("  rollouts: %s (BR)", agent_name)
            br_policy, br_params = brs[agent_name]
            ep_counts = env_cfg.rollout_two_policy(
                env, br_policy, br_params, policy, params, layout, num_episodes, seed,
            )
        else:
            log.info("  rollouts: %s (self-play)", agent_name)
            ep_counts = env_cfg.rollout(env, policy, layout, num_episodes, seed, params=params)
        ep_vectors = np.stack(
            [env_cfg.to_vector(c, env_cfg.score_norm, env_cfg.length_norm) for c in ep_counts]
        )
        theta = ep_vectors.mean(axis=0)
        theta_rows.append(theta)
        agent_names.append(agent_name)

        per_agent_records.append(
            dict(
                agent=agent_name,
                env=env_cfg.name,
                num_episodes=num_episodes,
                **{
                    name: float(theta[i]) for i, name in enumerate(env_cfg.feature_names)
                },
                mean_final_score=float(np.mean([c.final_score for c in ep_counts])),
                mean_episode_length=float(np.mean([c.episode_length for c in ep_counts])),
            )
        )

    theta = np.stack(theta_rows)
    pd_payload = population_diversity(theta)

    csv_path = output_dir / "features.csv"
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(per_agent_records[0].keys()))
        writer.writeheader()
        writer.writerows(per_agent_records)

    json_payload = {
        "env": env_cfg.name,
        "num_agents": len(agent_names),
        "num_episodes": num_episodes,
        "seed": seed,
        "feature_names": env_cfg.feature_names,
        "agent_names": agent_names,
        "theta": theta.tolist(),
        "pd": pd_payload,
    }
    with (output_dir / "pd.json").open("w") as fh:
        json.dump(json_payload, fh, indent=2)

    # PCA on the SAME normalized theta that K/cosine/heatmap use, so every
    # downstream figure is consistent with the det(K) metric. Raw theta stays
    # available in pd.json (pd_payload['theta_raw']) and the top-level 'theta'.
    save_pca_plot(
        np.array(pd_payload["theta_norm"]),
        agent_names,
        output_dir / f"pca_{env_cfg.name}.pdf",
        f"PCA of normalized theta vectors -- {env_cfg.name}",
    )
    save_cosine_heatmap(
        np.array(pd_payload["cosine"]),
        agent_names,
        output_dir / f"heatmap_{env_cfg.name}.pdf",
        f"Pairwise cosine similarity -- {env_cfg.name}",
    )

    log.info(
        "  PD = det(K) = %.6e  (log det = %.4f, sign = %d)  -- %s",
        pd_payload["det_K"],
        pd_payload["log_det_K"],
        pd_payload["sign"],
        env_cfg.name,
    )
    return json_payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Population Diversity for the heuristic teammate suite.")
    parser.add_argument(
        "--env",
        choices=["lbf", "overcooked", "all"],
        default="lbf",
        help="Environment to compute PD for. 'all' iterates over lbf+overcooked.",
    )
    parser.add_argument(
        "--variant",
        default=None,
        help=(
            "Layout variant for lbf or overcooked. "
            "lbf: lbf_7x7_nolevels (default) or lbf_12x12. "
            "overcooked: cramped_room (default), coord_ring, etc."
        ),
    )
    parser.add_argument("--num-episodes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        default="results/population_diversity",
        help="Per-env subdirectories are created under this root.",
    )
    parser.add_argument(
        "--full-heldout",
        action="store_true",
        help="Use the full eval set from evaluation/configs/global_heldout_settings.yaml (heuristics + RL partners + BC + OBL) instead of the heuristic-only suite.",
    )
    parser.add_argument(
        "--br-paired",
        action="store_true",
        help=(
            "Pair each partner with its trained best-response (canonical Wang et al. 2024 PD). "
            "Requires --br-root pointing at a directory tree of saved_train_run BR checkpoints. "
            "If a BR is missing for a partner, that partner falls back to self-play with a logged warning."
        ),
    )
    parser.add_argument(
        "--br-root",
        default=None,
        help=(
            "Root directory for BR checkpoints. Expected layout: <br_root>/<partner_name>/saved_train_run/. "
            "Typical setup: download jaxaht/eval-teammates-br/<env>/ from HF and point --br-root at the local copy."
        ),
    )
    parser.add_argument(
        "--rotate-teammates",
        action="store_true",
        help=(
            "Characterize the ROTATE-generated teammates (final_params_conf) loaded from a "
            "heldout_xp-style yaml via the open_ended custom_loader, instead of the heuristic/heldout suite."
        ),
    )
    parser.add_argument(
        "--rotate-config",
        default="evaluation/configs/heldout_xp_rotate_lbf.yaml",
        help="Path (abs or repo-relative) to the heldout_xp-style yaml defining the ROTATE run.",
    )
    parser.add_argument(
        "--rotate-key",
        default="lbf",
        help="Key under heldout_set/best_response_set in the ROTATE yaml (default 'lbf').",
    )
    parser.add_argument(
        "--rotate-limit",
        type=int,
        default=None,
        help="Load only the first N ROTATE teammates (truncates idx_list; for small smoke tests).",
    )
    parser.add_argument(
        "--rotate-pair-br",
        action="store_true",
        help="Pair each ROTATE teammate with its co-trained BR (final_params_br) instead of self-play.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    env_targets: List[str]
    if args.env == "all":
        env_targets = ["lbf", "overcooked"]
    else:
        env_targets = [args.env]

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.br_paired and not args.full_heldout:
        log.warning("--br-paired implies --full-heldout (need a partner set to BR against); enabling --full-heldout.")
        args.full_heldout = True
    if args.br_paired and not args.br_root:
        raise ValueError("--br-paired requires --br-root pointing at the local BR checkpoint root.")

    br_root = Path(args.br_root) if args.br_root else None

    summary: Dict[str, Any] = {"runs": [], "full_heldout": args.full_heldout, "br_paired": args.br_paired}
    for env_name in env_targets:
        try:
            if env_name == "lbf":
                variant = args.variant or "lbf"
                env_cfg = env_config_for_lbf(variant)
                # In THIS repo the heldout key and task name are both plain "lbf".
                yaml_key = "lbf"
                task_name = "lbf"
                out_subdir = "lbf"
            elif env_name == "overcooked":
                variant = args.variant or "cramped_room"
                env_cfg = env_config_for_overcooked(variant)
                yaml_key = f"overcooked-v1/{variant}"
                task_name = f"overcooked-v1/{variant}"
                out_subdir = f"overcooked-{variant}"
            else:
                raise ValueError(env_name)
            if args.full_heldout:
                out_subdir = f"{out_subdir}_full"
            if args.br_paired:
                out_subdir = f"{out_subdir}_brpaired"
            if args.rotate_teammates:
                out_subdir = f"{out_subdir}_rotate"
                if args.rotate_pair_br:
                    out_subdir = f"{out_subdir}_brpaired"
            payload = compute_pd_for_env(
                env_cfg,
                args.num_episodes,
                args.seed,
                output_root / out_subdir,
                full_heldout=args.full_heldout,
                heldout_yaml_key=yaml_key if args.full_heldout else None,
                task_name=task_name if (args.full_heldout or args.rotate_teammates) else None,
                br_paired=args.br_paired,
                br_root=br_root,
                rotate_teammates=args.rotate_teammates,
                rotate_config=args.rotate_config,
                rotate_key=args.rotate_key,
                rotate_limit=args.rotate_limit,
                rotate_pair_br=args.rotate_pair_br,
            )
            summary["runs"].append({"env": env_name, "pd": payload["pd"]["det_K"], "n_agents": payload["num_agents"]})
        except NotImplementedError as exc:
            log.warning("skipping %s: %s", env_name, exc)
            summary["runs"].append({"env": env_name, "pd": None, "skipped_reason": str(exc)})
        except Exception as exc:
            log.exception("failed %s: %s", env_name, exc)
            summary["runs"].append({"env": env_name, "pd": None, "error": str(exc)[:200]})

    with (output_root / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)

    print("\nPD summary:")
    for entry in summary["runs"]:
        if entry["pd"] is None:
            print(f"  {entry['env']}: skipped ({entry.get('skipped_reason', 'no reason given')[:80]}...)")
        else:
            print(f"  {entry['env']}: det(K) = {entry['pd']:.6e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

