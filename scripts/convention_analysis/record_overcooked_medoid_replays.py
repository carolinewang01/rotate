#!/usr/bin/env python
"""Record mp4 replays of Overcooked teammates paired with their co-trained best responses,
using the population-diversity rollout convention (agent_0 = BR, agent_1 = teammate, highlighted;
seeding as in rollout_two_policy).

Usage:
    PYTHONPATH=$PWD python scripts/convention_analysis/record_overcooked_medoid_replays.py \
        --yaml evaluation/configs/heldout_xp_rotate_cc.yaml --idx-list 14,15,4 --cluster-list 1,2,3 \
        --name-list onion_specialist,handoff_receiver,standoff_disengaged --num-eps 3 --seed 0 \
        --variant counter_circuit --rotate-key overcooked-v1/counter_circuit --output-dir <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")

import jax
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.population_diversity.compute_population_diversity import env_config_for_overcooked
from scripts.population_diversity.pd_rollouts import load_rotate_teammates_for_pd, _idx_suffix
from envs.overcooked_v1.adhoc_overcooked_visualizer import AdHocOvercookedVisualizer


def _idx_of(label: str) -> int:
    """Return the trailing open-ended iteration index from a '(seed, iter)' label."""
    suf = _idx_suffix(label)  # e.g. "0, 14"
    return int(suf.split(",")[-1].strip())


def rollout_collect_states(env, br_policy, br_params, tm_policy, tm_params,
                           seed: int, ep_idx: int, max_steps: int):
    """Run one episode `ep_idx` as in rollout_two_policy (same rng splitting) and return the per-step env states."""
    init_done = {k: jnp.zeros((1), dtype=bool) for k in env.agents + ["__all__"]}

    rng_master = jax.random.PRNGKey(seed)
    ep_rng = None
    for _ in range(ep_idx + 1):
        rng_master, ep_rng = jax.random.split(rng_master)
    ep_rng, reset_rng = jax.random.split(ep_rng)
    obs, env_state = env.reset(reset_rng)

    hstate_0 = br_policy.init_hstate(1, aux_info={"agent_id": 0})
    hstate_1 = tm_policy.init_hstate(1, aux_info={"agent_id": 1})
    done_prev = init_done

    states = [env_state]      # wrapped LogEnvState list, incl. initial reset
    episode_return = 0.0
    step_i = 0

    for step_i in range(max_steps):
        # get_avail_actions on the UNWRAPPED state (repo convention)
        avail = env.get_avail_actions(env_state.env_state)
        avail = jax.lax.stop_gradient(avail)
        avail_0 = avail["agent_0"].astype(jnp.float32)
        avail_1 = avail["agent_1"].astype(jnp.float32)

        ep_rng, a0_rng, a1_rng, step_rng = jax.random.split(ep_rng, 4)
        act_0, hstate_0 = br_policy.get_action(
            params=br_params,
            obs=obs["agent_0"].reshape(1, 1, -1),
            done=done_prev["agent_0"].reshape(1, 1),
            avail_actions=avail_0,
            hstate=hstate_0,
            rng=a0_rng,
            aux_obs=None,
            env_state=env_state,
            test_mode=False,
        )
        act_0 = int(act_0.squeeze())
        act_1, hstate_1 = tm_policy.get_action(
            params=tm_params,
            obs=obs["agent_1"].reshape(1, 1, -1),
            done=done_prev["agent_1"].reshape(1, 1),
            avail_actions=avail_1,
            hstate=hstate_1,
            rng=a1_rng,
            aux_obs=None,
            env_state=env_state,
            test_mode=False,
        )
        act_1 = int(act_1.squeeze())

        env_act = {"agent_0": act_0, "agent_1": act_1}
        obs, env_state, reward, done, info = env.step(step_rng, env_state, env_act)
        states.append(env_state)
        episode_return += float(reward["agent_0"])
        done_prev = done
        if bool(done["__all__"]):
            break

    return states, episode_return, step_i + 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="Path to heldout_xp_rotate_cc.yaml")
    ap.add_argument("--idx-list", required=True,
                    help="Comma-separated open-ended iteration indices of the medoids "
                         "(e.g. 14,15,4,5,7,10,13).")
    ap.add_argument("--cluster-list", required=True,
                    help="Comma-separated cluster numbers aligned to --idx-list.")
    ap.add_argument("--name-list", required=True,
                    help="Comma-separated convention names aligned to --idx-list.")
    ap.add_argument("--num-eps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--variant", default="counter_circuit")
    ap.add_argument("--rotate-key", default="overcooked-v1/counter_circuit")
    ap.add_argument("--task-name", default="overcooked-v1")
    ap.add_argument("--fps", type=int, default=8)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    idx_list = [int(x) for x in args.idx_list.split(",")]
    cluster_list = [int(x) for x in args.cluster_list.split(",")]
    name_list = [x.strip() for x in args.name_list.split(",")]
    assert len(idx_list) == len(cluster_list) == len(name_list), \
        "idx-list, cluster-list, and name-list must have equal length"

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Build env exactly as PD does.
    env_cfg = env_config_for_overcooked(args.variant)
    env, env_kwargs = env_cfg.build_env()
    avs = int(env.agent_view_size)  # forwarded through the wrappers
    print(f"env agent_view_size = {avs}")

    # Load teammates + co-trained BRs via the PD loader.
    print(f"Loading ROTATE teammates + BRs from {args.yaml} ...")
    loaded_conf = load_rotate_teammates_for_pd(
        env, env_kwargs, args.task_name, args.yaml, args.rotate_key, args.seed, which="conf",
    )
    loaded_br = load_rotate_teammates_for_pd(
        env, env_kwargs, args.task_name, args.yaml, args.rotate_key, args.seed, which="br",
    )
    conf_by_idx = {_idx_of(l): (e[0], e[1]) for l, e in loaded_conf.items()}
    br_by_suffix = {_idx_suffix(l): (e[0], e[1]) for l, e in loaded_br.items()}
    conf_label_by_idx = {_idx_of(l): l for l in loaded_conf.keys()}
    print(f"Loaded {len(conf_by_idx)} teammates, {len(br_by_suffix)} BRs.")

    visualizer = AdHocOvercookedVisualizer()

    # (cluster, idx, name, medoid_dir, [(ep, return, length, mp4_path), ...])
    index_entries: List[Tuple] = []

    for cluster, idx, name in zip(cluster_list, idx_list, name_list):
        if idx not in conf_by_idx:
            raise KeyError(f"idx {idx} not found among loaded teammates: "
                           f"{sorted(conf_by_idx.keys())}")
        tm_policy, tm_params = conf_by_idx[idx]
        suf = _idx_suffix(conf_label_by_idx[idx])
        if suf not in br_by_suffix:
            raise KeyError(f"no co-trained BR for teammate idx {idx} (suffix {suf!r})")
        br_policy, br_params = br_by_suffix[suf]

        medoid_dir = out_root / f"cluster{cluster}_idx{idx}_{name}"
        medoid_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== cluster {cluster}  idx {idx}  {name} ===")

        ep_records = []
        for e in range(args.num_eps):
            states, ep_return, ep_len = rollout_collect_states(
                env, br_policy, br_params, tm_policy, tm_params,
                args.seed, e, args.max_steps,
            )
            # unwrap: LogEnvState.env_state -> WrappedEnvState.env_state -> raw State
            raw_states = [s.env_state.env_state for s in states]
            mp4_path = medoid_dir / f"ep{e + 1}.mp4"
            visualizer.animate_mp4(
                state_seq=raw_states,
                agent_view_size=avs,
                highlight_agent_idx=1,   # highlight the TEAMMATE (agent_1)
                filename=str(mp4_path),
                fps=args.fps,
            )
            size = mp4_path.stat().st_size if mp4_path.exists() else 0
            print(f"  ep{e + 1}: len={ep_len:>3} return={ep_return:.2f} "
                  f"mp4={size / 1024:.1f}KB -> {mp4_path.name}")
            ep_records.append((e + 1, ep_return, ep_len, mp4_path))

        index_entries.append((cluster, idx, name, medoid_dir, ep_records))

    # INDEX.md
    lines = ["# Overcooked counter_circuit ROTATE cluster-medoid replays", "",
             "agent_0 = co-trained BR, agent_1 = teammate (characterized, **highlighted**). "
             f"{args.num_eps} episodes each, seed {args.seed}, "
             f"agent_view_size {avs}, fps {args.fps}.", "",
             "Return is the sum of agent_0's per-step reward (with reward shaping).", ""]
    for cluster, idx, name, medoid_dir, ep_records in sorted(index_entries):
        rel = medoid_dir.name
        lines.append(f"## cluster {cluster} — `{name}` (teammate rotate_conf (0, {idx}))")
        for (e, ep_return, ep_len, mp4_path) in ep_records:
            lines.append(f"- `{rel}/ep{e}.mp4` — return {ep_return:.2f}, length {ep_len}")
        lines.append("")
    (out_root / "INDEX.md").write_text("\n".join(lines) + "\n")
    print(f"\nWrote INDEX.md and {len(index_entries)} medoid folders under {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
