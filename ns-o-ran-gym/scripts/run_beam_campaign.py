#!/usr/bin/env python3
"""BEAM campaign: online training block + greedy evaluation on real ns-3 runs.

Phase 1 (train): ``--train-episodes`` sequential episodes share one persistent
bandit (paper schedule 1 -> 0.05 over 1000 epochs); each episode is a full ns-3
run (~90 min wall), RngRun seeds ``--train-seed-base`` + i.

Phase 2 (eval): one greedy episode per ``--eval-seeds`` with the frozen bandit
(no exploration, no updates); runs land in ``eval/`` and are aggregated with
``examples/compare_runs.py`` exactly like the other baselines.

Memory rule (OOM lesson, 29/10): at most ``--workers`` concurrent ns-3
simulations (default 3).
"""

from __future__ import annotations

import argparse
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / ".venv" / "bin" / "python"


def _optional(args: argparse.Namespace) -> list[str]:
    extra: list[str] = []
    if args.quantiles_file:
        extra += ["--quantiles-file", args.quantiles_file]
    if getattr(args, "theta_metric", "prb") != "prb":
        extra += ["--theta-metric", str(args.theta_metric)]
    if getattr(args, "tb_max", None) is not None:
        extra += ["--tb-max", str(args.tb_max)]
    return extra


def train_command(args: argparse.Namespace) -> list[str]:
    command = [
        str(PYTHON), "examples/beam_run.py",
        "--mode", "train",
        "--episodes", str(args.train_episodes),
        "--seed", str(args.train_seed_base),
        "--bandit-state", args.bandit_state,
        "--config", args.config,
        "--ns3_path", args.ns3_path,
        "--output_folder", str(Path(args.output_root) / "train"),
    ] + _optional(args)
    if args.skip_build:
        command.append("--skip-build")
    return command


def eval_command(args: argparse.Namespace, seed: int) -> list[str]:
    command = [
        str(PYTHON), "examples/beam_run.py",
        "--mode", "eval",
        "--episodes", "1",
        "--seed", str(seed),
        "--bandit-state", args.bandit_state,
        "--config", args.config,
        "--ns3_path", args.ns3_path,
        "--output_folder", str(Path(args.output_root) / "eval"),
    ] + _optional(args)
    if args.skip_build:
        command.append("--skip-build")
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-episodes", type=int, default=5)
    parser.add_argument("--train-seed-base", type=int, default=700)
    parser.add_argument("--eval-seeds", type=int, nargs="+",
                        default=[555, 556, 557, 558, 559])
    parser.add_argument("--skip-train", action="store_true",
                        help="Reuse the frozen bandit and run evaluations only.")
    parser.add_argument("--output-root", default="examples/output/paper_beam")
    parser.add_argument("--bandit-state", default=None,
                        help="Default: <output-root>/bandit_state.json")
    parser.add_argument("--workers", type=int, default=3,
                        help="Concurrent ns-3 simulations in the eval phase.")
    parser.add_argument("--skip-build", action="store_true",
                        help="Pass --skip-build to every beam_run.py invocation: "
                             "reuse the current ns-3 build (the CMake configure "
                             "step is not concurrency safe — three evals started "
                             "at once crashed on 03/11 while running ./ns3 "
                             "configure simultaneously).")
    parser.add_argument(
        "--config",
        default="src/environments/scenario_configurations/paper_es_use_case.json",
    )
    parser.add_argument("--ns3_path",
                        default="/mnt/legitbet/elioth_sbrc/ns-3-mmwave-oran/")
    parser.add_argument("--quantiles-file", default=None,
                        help="JSON with the reward-component scale measured on the "
                             "baseline runs; forwarded to every beam_run.py call.")
    parser.add_argument("--theta-metric", choices=("prb", "tb"), default="prb")
    parser.add_argument("--tb-max", type=float, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.bandit_state is None:
        args.bandit_state = str(Path(args.output_root) / "bandit_state.json")

    print("TRAIN (sequencial, bandit persistente):")
    print("  " + " ".join(train_command(args)))
    print("EVAL (greedy, congelado, %d seeds):" % len(args.eval_seeds))
    for seed in args.eval_seeds:
        print("  " + " ".join(eval_command(args, seed)))
    if args.dry_run:
        return 0

    if not args.skip_train:
        t0 = time.time()
        result = subprocess.run(train_command(args), cwd=REPO)
        print(f"train block exit={result.returncode} wall={time.time() - t0:.0f}s")
        if result.returncode != 0:
            return result.returncode

    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(subprocess.run, eval_command(args, seed), cwd=REPO): seed
            for seed in args.eval_seeds
        }
        for fut in as_completed(futures):
            seed = futures[fut]
            res = fut.result()
            if res.returncode != 0:
                failures += 1
            print(f"eval seed {seed}: exit={res.returncode}")

    print(f"campaign done: {len(args.eval_seeds) - failures}/{len(args.eval_seeds)} "
          f"evals ok -> {args.output_root}/eval")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
