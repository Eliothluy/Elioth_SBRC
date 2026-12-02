#!/usr/bin/env python3
"""Run the BEAM multi-agent bandit (NOMS 2026) on the live paper scenario.

Drives ``EnergySavingEnv`` with the BEAM policy: seven independent two-armed
bandits (one per NR cell 2..8) learning online from the shared scalar reward
of paper Eq. 4, evaluated on real ns-3 simulations (no synthetic data).

The bandit state persists across episodes (and across runs, via
``--bandit-state``), so a campaign is: a sequence of ``--mode train`` episodes
(decaying epsilon-greedy) followed by ``--mode eval`` episodes (greedy, no
updates) whose runs feed ``compare_runs.py`` like any baseline.

Usage (one training block of 5 episodes)::

    python examples/beam_run.py --mode train --episodes 5 --seed 700 \
        --bandit-state examples/output/paper_beam/bandit_state.json \
        --config src/environments/scenario_configurations/paper_es_use_case.json \
        --ns3_path ../ns-3-mmwave-oran \
        --output_folder examples/output/paper_beam/train
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:  # make ``environments`` importable
    sys.path.insert(0, str(_SRC))

from environments.es_env import CELL_IDS, N_CELLS  # noqa: E402
from nsoran.drl.beam import (  # noqa: E402
    BeamBandit,
    BeamConfig,
    beam_components,
    compute_beam_reward,
)

DEFAULT_CONFIG = (
    _REPO_ROOT / "src/environments/scenario_configurations/paper_es_use_case.json"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beam_run.py",
        description="Run BEAM (multi-agent binary bandit) on the live ns-3 scenario.",
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument(
        "--ns3_path", default="/mnt/legitbet/elioth_sbrc/ns-3-mmwave-oran/"
    )
    parser.add_argument(
        "--output_folder", default="examples/output/paper_beam/train"
    )
    parser.add_argument("--seed", type=int, default=700, help="First ns-3 RngRun seed.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--mode", choices=("train", "eval"), default="train",
        help="train: decaying epsilon-greedy with updates; eval: greedy, frozen.",
    )
    parser.add_argument(
        "--bandit-state", default=None,
        help="Path of the persistent bandit JSON (created on first use).",
    )
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument(
        "--quantiles-file", default=None,
        help="JSON {phi,psi,xi: [min, max]} with the uniform-quantile scale of the raw "
             "reward components, measured on the baseline runs of the same scenario. "
             "Default: the constants built into nsoran.drl.beam.",
    )
    parser.add_argument(
        "--bandit-seed", type=int, default=0, help="RNG seed of the bandit sampler."
    )
    parser.add_argument("--optimized", action="store_true")
    parser.add_argument(
        "--skip-build", action="store_true",
        help="Reuse the current ns-3 build: skip the (not concurrency safe) "
             "CMake configure/build step, like energy_saving.py --skip-build. "
             "Parallel campaigns must build once and then pass this flag.",
    )
    parser.add_argument(
        "--theta-metric",
        choices=("prb", "tb"),
        default="prb",
        help="Metric used inside theta (prb=RRU.PrbUsedDl/139, tb=TB.TotNbrDl.1/tb_max).",
    )
    parser.add_argument(
        "--tb-max",
        type=float,
        default=None,
        help="Normalisation denominator B_max for --theta-metric tb (default: quantiles['tb_max'] or 1000).",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    from environments.es_env import EnergySavingEnv

    quantiles = None
    if args.quantiles_file:
        with open(args.quantiles_file, "r", encoding="utf-8") as handle:
            quantiles = {name: tuple(float(v) for v in par) for name, par in json.load(handle).items()}
        print(f"Reward quantiles loaded from {args.quantiles_file}: {quantiles}")

    if args.tb_max is not None:
        tb_max = float(args.tb_max)
    elif quantiles and "tb_max" in quantiles:
        tb_entry = quantiles["tb_max"]
        tb_max = float(tb_entry[-1]) if isinstance(tb_entry, (tuple, list)) else float(tb_entry)
    else:
        tb_max = 1000.0

    bandit_path = Path(args.bandit_state) if args.bandit_state else None
    if bandit_path is not None and bandit_path.exists():
        bandit = BeamBandit.load(bandit_path)
        print(f"Bandit state loaded from {bandit_path} (epoch {bandit.epoch})")
    else:
        bandit = BeamBandit(
            BeamConfig(
                seed=args.bandit_seed,
                theta_metric=args.theta_metric,
                tb_max=tb_max,
            )
        )
        print("Bandit initialized from scratch")

    with open(args.config, "r", encoding="utf-8") as handle:
        scenario_configuration = json.load(handle)

    env = EnergySavingEnv(
        ns3_path=args.ns3_path,
        scenario_configuration=scenario_configuration,
        output_folder=args.output_folder,
        optimized=args.optimized,
        skip_build=args.skip_build,
    )

    out_root = Path(args.output_folder)
    out_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict] = []

    for episode in range(args.episodes):
        seed = args.seed + episode
        started = time.time()
        print(f"[{args.mode}] episode {episode + 1}/{args.episodes} | seed {seed} "
              f"| epsilon={bandit.config.epsilon(bandit.epoch):.3f}")
        observation, info = env.reset(seed=seed)
        log_path = out_root / f"beam_{args.mode}_seed{seed}.csv"
        ep_reward = 0.0
        steps = 0
        with open(log_path, "w", newline="") as log_handle:
            writer = csv.writer(log_handle)
            writer.writerow(
                ["step", "action", "bs_on", "r_beam", "phi", "theta", "psi", "xi"]
            )
            try:
                for step in range(1, args.num_steps + 1):
                    bits, action = bandit.act(mode=args.mode)
                    observation, _reward_env, terminated, truncated, info = env.step(action)
                    totals = info.get("raw_kpms", {}).get("totals", {})
                    cells = info.get("raw_kpms", {}).get("cells", {})
                    theta_metric = args.theta_metric
                    if theta_metric == "tb":
                        sched = [cells.get(str(c), {}).get("tb_total", 0.0) for c in CELL_IDS]
                        components = beam_components(totals, sched, denom=tb_max)
                    else:
                        prb = [cells.get(str(c), {}).get("prb_used", 0.0) for c in CELL_IDS]
                        components = beam_components(totals, prb, denom=139.0)
                    r_beam, _norm = compute_beam_reward(components, quantiles=quantiles)
                    if args.mode == "train":
                        bandit.update(bits, r_beam)
                    ep_reward += r_beam
                    steps = step
                    writer.writerow(
                        [step, action, totals.get("bs_on", ""), f"{r_beam:.6f}",
                         f"{components['phi']:.1f}", f"{components['theta']:.4f}",
                         f"{components['psi']:.0f}", f"{components['xi']:.3f}"]
                    )
                    if step % 10 == 0:
                        print(f"  step {step:3d} action={action:3d} "
                              f"r_beam={r_beam:+.4f} elapsed={time.time() - started:.0f}s",
                              flush=True)
                    if terminated or truncated:
                        break
            finally:
                env.close()
        if bandit_path is not None and args.mode == "train":
            bandit.save(bandit_path)
        summary_rows.append({
            "mode": args.mode, "episode": episode, "seed": seed,
            "steps": steps, "reward_mean": ep_reward / max(steps, 1),
            "wall_s": round(time.time() - started, 1),
            "epsilon_next": round(bandit.config.epsilon(bandit.epoch), 4),
            "run_dir": str(env.sim_path),
        })
        print(f"  episode done: reward_mean={ep_reward / max(steps, 1):+.4f} "
              f"run={env.sim_path}")

    summary_path = out_root / f"beam_{args.mode}_summary_seed{args.seed}.json"
    summary_path.write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
