#!/usr/bin/env python
"""Record mp4 replays and textual traces of LBF teammates paired with their co-trained best
responses, using the population-diversity rollout convention (agent_0 = BR, agent_1 = teammate,
seeding as in rollout_two_policy). Writes ep<E>.mp4 and ep<E>_trace.txt per teammate.

Usage:
    PYTHONPATH=$PWD python scripts/convention_analysis/record_lbf_medoid_replays.py \
        --yaml evaluation/configs/heldout_xp_rotate_lbf.yaml --idx-list 23,21,18 --cluster-list 1,2,3 \
        --num-eps 3 --seed 0 --output-dir <dir>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")

import jax
import jax.numpy as jnp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.population_diversity.compute_population_diversity import env_config_for_lbf
from scripts.population_diversity.pd_rollouts import (
    load_rotate_teammates_for_pd,
    _idx_suffix,
    _lbf_agent_positions,
    _lbf_food_positions,
    _lbf_step_index,
)

# LBF Jumanji action layout
NOOP, NORTH, SOUTH, WEST, EAST, LOAD = range(6)
ACTION_NAMES = {NOOP: "NOOP", NORTH: "N", SOUTH: "S", WEST: "W", EAST: "E", LOAD: "LOAD"}


def _idx_of(label: str) -> int:
    """Return the trailing open-ended iteration index from a '(seed, iter)' label."""
    suf = _idx_suffix(label)  # e.g. "0, 23"
    return int(suf.split(",")[-1].strip())


def _manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def rollout_collect_states(env, br_policy, br_params, tm_policy, tm_params,
                           seed: int, ep_idx: int, max_steps: int):
    """Run one episode `ep_idx` as in rollout_two_policy (same rng splitting) and return the per-step env states and actions."""
    init_done = {k: jnp.zeros((1), dtype=bool) for k in env.agents + ["__all__"]}

    rng_master = jax.random.PRNGKey(seed)
    ep_rng = None
    # advance the master key exactly as rollout_two_policy does, one split per ep
    for _ in range(ep_idx + 1):
        rng_master, ep_rng = jax.random.split(rng_master)
    ep_rng, reset_rng = jax.random.split(ep_rng)
    obs, env_state = env.reset(reset_rng)

    hstate_0 = br_policy.init_hstate(1, aux_info={"agent_id": 0})
    hstate_1 = tm_policy.init_hstate(1, aux_info={"agent_id": 1})
    done_prev = init_done

    states = [env_state]      # wrapped LogEnvState list, incl. initial reset
    actions: List[Tuple[int, int]] = []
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
        actions.append((act_0, act_1))
        states.append(env_state)
        episode_return += float(reward["agent_0"])
        done_prev = done
        if bool(done["__all__"]):
            break

    return states, actions, episode_return, step_i + 1


def write_trace(path: Path, states, actions, episode_return, ep_len,
                cluster: int, idx: int, ep_num: int) -> None:
    """Write a grounded textual trace and summary. agent_0=BR, agent_1=teammate."""
    lines: List[str] = []
    lines.append(f"# LBF ROTATE medoid replay trace")
    lines.append(f"# cluster {cluster}  medoid rotate_conf (0, {idx})  episode {ep_num}")
    lines.append(f"# agent_0 = co-trained BR    agent_1 = teammate (characterized)")
    lines.append(f"# actions: NOOP N S W E LOAD ; positions are (row,col)")
    lines.append("")

    # bookkeeping for the summary
    loads_a0 = 0
    loads_a1 = 0
    coop_loads = 0
    # (fruit rc) -> {agent_idx: first step adjacent}
    first_adjacent: Dict[Tuple[int, int], Dict[int, int]] = {}
    # (fruit rc) -> arrival-first agent, recorded at the coop-load event
    coop_arrival: List[Tuple[Tuple[int, int], str]] = []
    a1_waited = 0  # steps agent_1 adjacent to some uneaten fruit but did not LOAD

    for t in range(len(actions)):
        s_pre = states[t]
        s_post = states[t + 1]
        a0, a1 = actions[t]
        p0, p1 = _lbf_agent_positions(s_pre)
        foods_pre = _lbf_food_positions(s_pre)      # list of (r,c,lvl) uneaten
        foods_post = _lbf_food_positions(s_post)
        step_idx = _lbf_step_index(s_pre)
        order_idx = step_idx if step_idx >= 0 else t

        # update first-adjacency bookkeeping over uneaten fruits (pre-state)
        for (r, c, _lvl) in foods_pre:
            key = (r, c)
            slot = first_adjacent.setdefault(key, {})
            if _manhattan(p0, (r, c)) == 1 and 0 not in slot:
                slot[0] = order_idx
            if _manhattan(p1, (r, c)) == 1 and 1 not in slot:
                slot[1] = order_idx

        pre_set = {(r, c, l) for (r, c, l) in foods_pre}
        post_set = {(r, c, l) for (r, c, l) in foods_post}
        eaten = pre_set - post_set

        # agent_1 waiting: adjacent to some uneaten fruit but did not LOAD
        a1_adj_any = any(_manhattan(p1, (r, c)) == 1 for (r, c, _l) in foods_pre)
        if a1_adj_any and a1 != LOAD:
            a1_waited += 1

        # attribute loads
        load_notes = []
        for (r, c, lvl) in eaten:
            d0 = _manhattan(p0, (r, c))
            d1 = _manhattan(p1, (r, c))
            a0_loaded = (a0 == LOAD and d0 == 1)
            a1_loaded = (a1 == LOAD and d1 == 1)
            if a0_loaded:
                loads_a0 += 1
            if a1_loaded:
                loads_a1 += 1
            cooperative = (d0 == 1 and d1 == 1)
            if cooperative:
                coop_loads += 1
                slot = first_adjacent.get((r, c), {})
                t0 = slot.get(0)
                t1 = slot.get(1)
                if t0 is None and t1 is None:
                    who = "tie/unknown"
                elif t1 is None:
                    who = "agent_0(BR)"
                elif t0 is None:
                    who = "agent_1(TM)"
                elif t1 < t0:
                    who = "agent_1(TM)"
                elif t0 < t1:
                    who = "agent_0(BR)"
                else:
                    who = "tie"
                coop_arrival.append(((r, c), who))
                load_notes.append(
                    f"LOADED fruit@({r},{c})lvl{lvl} COOP (arrived first: {who})"
                )
            else:
                who_loaded = "a0" if a0_loaded else ("a1" if a1_loaded else "?")
                load_notes.append(
                    f"LOADED fruit@({r},{c})lvl{lvl} SOLO by {who_loaded}"
                )

        remaining = ", ".join(f"({r},{c})L{l}" for (r, c, l) in foods_pre) or "none"
        note = ("  <<< " + "; ".join(load_notes)) if load_notes else ""
        lines.append(
            f"t={step_idx:>3} | a0(BR) {str(p0):<7} {ACTION_NAMES[a0]:<4} | "
            f"a1(TM) {str(p1):<7} {ACTION_NAMES[a1]:<4} | fruits: {remaining}{note}"
        )

    # ---- summary ----
    lines.append("")
    lines.append("=" * 60)
    lines.append("SUMMARY")
    lines.append(f"  episode length          : {ep_len} steps")
    lines.append(f"  total loads agent_0(BR) : {loads_a0}")
    lines.append(f"  total loads agent_1(TM) : {loads_a1}")
    lines.append(f"  cooperative loads       : {coop_loads}")
    if coop_arrival:
        for (rc, who) in coop_arrival:
            lines.append(f"    coop fruit@{rc}: arrived first = {who}")
    else:
        lines.append("    (no cooperative loads this episode)")
    lines.append(f"  agent_1 'waited' steps  : {a1_waited}  "
                 f"(adjacent to a fruit but did not LOAD)")
    lines.append(f"  final return (agent_0)  : {episode_return:.3f}")
    lines.append("=" * 60)

    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", required=True, help="Path to heldout_xp_rotate_lbf.yaml")
    ap.add_argument("--idx-list", required=True,
                    help="Comma-separated open-ended iteration indices of the medoids "
                         "(e.g. 23,21,18,5,6,7,27).")
    ap.add_argument("--cluster-list", required=True,
                    help="Comma-separated cluster numbers aligned to --idx-list.")
    ap.add_argument("--num-eps", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=128)
    ap.add_argument("--rotate-key", default="lbf")
    ap.add_argument("--task-name", default="lbf")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    idx_list = [int(x) for x in args.idx_list.split(",")]
    cluster_list = [int(x) for x in args.cluster_list.split(",")]
    assert len(idx_list) == len(cluster_list), "idx-list and cluster-list length mismatch"

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Build env exactly as PD does.
    env_cfg = env_config_for_lbf("lbf")
    env, env_kwargs = env_cfg.build_env()

    # Load teammates + co-trained BRs via the PD loader.
    print(f"Loading ROTATE teammates + BRs from {args.yaml} ...")
    loaded_conf = load_rotate_teammates_for_pd(
        env, env_kwargs, args.task_name, args.yaml, args.rotate_key, args.seed, which="conf",
    )
    loaded_br = load_rotate_teammates_for_pd(
        env, env_kwargs, args.task_name, args.yaml, args.rotate_key, args.seed, which="br",
    )
    # index -> (policy, params)
    conf_by_idx = {_idx_of(l): (e[0], e[1]) for l, e in loaded_conf.items()}
    br_by_suffix = {_idx_suffix(l): (e[0], e[1]) for l, e in loaded_br.items()}
    # teammate label per idx (to recover its exact suffix for BR pairing)
    conf_label_by_idx = {_idx_of(l): l for l in loaded_conf.keys()}
    print(f"Loaded {len(conf_by_idx)} teammates, {len(br_by_suffix)} BRs.")

    index_entries: List[Tuple[int, int, Path]] = []

    for cluster, idx in zip(cluster_list, idx_list):
        if idx not in conf_by_idx:
            raise KeyError(f"idx {idx} not found among loaded teammates: "
                           f"{sorted(conf_by_idx.keys())}")
        tm_policy, tm_params = conf_by_idx[idx]
        suf = _idx_suffix(conf_label_by_idx[idx])
        if suf not in br_by_suffix:
            raise KeyError(f"no co-trained BR for teammate idx {idx} (suffix {suf!r})")
        br_policy, br_params = br_by_suffix[suf]

        medoid_dir = out_root / f"cluster{cluster}_medoid_idx{idx}"
        medoid_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== cluster {cluster}  medoid rotate_conf (0, {idx}) ===")

        for e in range(args.num_eps):
            states, actions, ep_return, ep_len = rollout_collect_states(
                env, br_policy, br_params, tm_policy, tm_params,
                args.seed, e, args.max_steps,
            )
            # mp4: pass WrappedEnvState list (strip the LogWrapper layer) to the
            # jumanji wrapper's animate, which extracts the raw jumanji State.
            mp4_path = medoid_dir / f"ep{e + 1}.mp4"
            anim = env.animate([s.env_state for s in states], interval=150)
            anim.save(str(mp4_path), writer="ffmpeg")
            import matplotlib.pyplot as plt
            plt.close("all")

            trace_path = medoid_dir / f"ep{e + 1}_trace.txt"
            write_trace(trace_path, states, actions, ep_return, ep_len,
                        cluster, idx, e + 1)

            size = mp4_path.stat().st_size if mp4_path.exists() else 0
            print(f"  ep{e + 1}: len={ep_len:>3} return={ep_return:.2f} "
                  f"mp4={size / 1024:.1f}KB -> {mp4_path.name}")

        index_entries.append((cluster, idx, medoid_dir))

    # INDEX.md
    idx_lines = ["# LBF ROTATE medoid replays", "",
                 "agent_0 = co-trained BR, agent_1 = teammate (characterized). "
                 f"{args.num_eps} episodes each, seed {args.seed}.", ""]
    for cluster, idx, medoid_dir in sorted(index_entries):
        rel = medoid_dir.name
        idx_lines.append(
            f"- **cluster {cluster}** medoid `rotate_conf (0, {idx})` -> "
            f"`{rel}/ep{{1..{args.num_eps}}}.mp4` + `ep{{1..{args.num_eps}}}_trace.txt`"
        )
    (out_root / "INDEX.md").write_text("\n".join(idx_lines) + "\n")
    print(f"\nWrote INDEX.md and {len(index_entries)} medoid folders under {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
