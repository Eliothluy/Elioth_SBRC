#!/usr/bin/env python3
"""Tier M dataset campaign driver (experiment-configs/dataset_plan.json).

Despacha a coleta de comportamento para treino offline em DUAS FASES
sequenciais, para respeitar o teto de 3 simulacoes ns-3 simultaneas
(regra de memoria do AGENTS.md):

- Fase 1 (scripted: keep / random / random-seconds): um job por run via
  examples/collect_run.py, pool com --workers;
- Fase 2 (heuristicas ns-3: static / dynamic): UM lote por vez, cada um com
  --jobs igual a --workers, e seeds repartidas por tupla (runs_per_tuple) —
  o run_paper_baselines expande seeds x tuplas (cross product), entao passar
  todas as seeds com todas as tuplas multiplicaria o orcamento por 3.

Retomavel: jobs scripted com database.db na pasta sao pulados; os lotes
heuristicos rodam sem --force (o runner pula os ja completos); o manifest
e escrito incrementalmente. Use --dry-run para conferir antes de disparar.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = REPO / ".venv" / "bin" / "python"
SCRIPTED = {"keep", "random", "random-seconds"}
DEFAULT_CONFIG = "src/environments/scenario_configurations/paper_es_use_case.json"


def entry_config(entry: dict) -> str:
    """Optional per-entry scenario config (e.g. the paper's non-uniform
    positioning variants nBsNoUesAlloc = xi in {1,2,3})."""
    return entry.get("config", DEFAULT_CONFIG)


def has_completed_run(run_dir: Path) -> bool:
    """True if any uuid subfolder under run_dir already has a database.db."""
    try:
        return any(run_dir.glob("*/database.db"))
    except OSError:
        return False


def scripted_jobs(entry: dict, output_dir: Path) -> list[tuple[str, list[str], Path]]:
    jobs = []
    for i in range(entry["runs"]):
        seed = entry["seed_start"] + i
        run_dir = output_dir / f"{entry['name']}_seed{seed}"
        if has_completed_run(run_dir):
            continue  # resume: skip completed
        cmd = [
            str(PYTHON), "examples/collect_run.py",
            "--config", entry_config(entry),
            "--ns3_path", str(REPO.parent / "ns-3-mmwave-oran"),
            "--output_folder", str(run_dir),
            "--policy", entry["policy"],
            "--seed", str(seed),
        ]
        jobs.append((f"{entry['name']}#{i}", cmd, run_dir))
    return jobs


def heuristic_batches(entry: dict, output_dir: Path, jobs_per_batch: int) -> list[tuple[str, list[str], Path]]:
    """One sequential batch command PER TUPLE with only that tuple's seeds.

    run_paper_baselines expands seeds x tuples (cross product), so chunking
    the seeds per tuple keeps the plan's runs_per_tuple budget exactly.
    """
    tuples = entry.get("tuples", [])
    per_tuple = entry.get("runs_per_tuple") or max(1, entry["runs"] // max(len(tuples), 1))
    batch_dir = output_dir / entry["name"]
    jobs = []
    for k, (a, b, c, d) in enumerate(tuples):
        chunk = [str(entry["seed_start"] + k * per_tuple + i) for i in range(per_tuple)]
        cmd = [
            str(PYTHON), "scripts/run_paper_baselines.py",
            "--config", entry_config(entry),
            "--ns3-path", str(REPO.parent / "ns-3-mmwave-oran"),
            "--output-dir", str(batch_dir),
            "--seeds", *chunk,
            "--baselines", entry["name"],
            "--tuples", f"{a},{b},{c},{d}",
            "--jobs", str(jobs_per_batch),
            "--skip-build",
        ]
        jobs.append((f"{entry['name']} tuple {a}-{b}-{c}-{d} ({per_tuple} runs)", cmd, batch_dir))
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="../experiment-configs/dataset_plan.json")
    parser.add_argument("--output-dir", default="examples/output/dataset_runs")
    parser.add_argument("--workers", type=int, default=3,
                        help="Concurrent ns-3 simulations (max 3: memory rule).")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.workers > 3:
        parser.error("--workers > 3 violates the machine memory rule (AGENTS.md).")

    plan = json.loads(Path(args.plan).read_text())
    output_dir = Path(args.output_dir)
    manifest_path = output_dir / "campaign_manifest.jsonl"

    scripted: list[tuple[str, list[str], Path]] = []
    batches: list[tuple[str, list[str], Path]] = []
    planned_runs = 0
    for entry in plan["behavior_policies"]:
        if entry["policy"] in SCRIPTED:
            planned_runs += entry["runs"]
            scripted += scripted_jobs(entry, output_dir)
        else:
            planned_runs += entry["runs"]
            batches += heuristic_batches(entry, output_dir, args.workers)

    print(f"plano: {planned_runs} runs (~{plan['expected_transitions']} transicoes) | "
          f"fase 1 scripted: {len(scripted)} jobs pendentes | "
          f"fase 2 lotes: {len(batches)} (sequenciais, {args.workers} sims/lote)")
    for name, cmd, out in scripted + batches:
        print(f"  - {name} -> {out}")
        if args.dry_run:
            print("      " + " ".join(cmd))
    if args.dry_run:
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.touch()

    def record(name: str, out: Path, code: int, wall: float) -> None:
        with open(manifest_path, "a") as fh:
            fh.write(json.dumps({"job": name, "output": str(out), "exit_code": code,
                                 "wall_s": wall,
                                 "ts": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")

    failures = 0

    # ---- Fase 1: scripted, pool de --workers --------------------------------
    def run_one(item):
        name, cmd, out = item
        t0 = time.time()
        res = subprocess.run(cmd, cwd=REPO)
        return name, out, res.returncode, round(time.time() - t0, 1)

    print(f"[fase 1] scripted: {len(scripted)} jobs, {args.workers} workers")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, job): job for job in scripted}
        for fut in as_completed(futures):
            name, out, code, wall = fut.result()
            record(name, out, code, wall)
            if code != 0:
                failures += 1
            print(f"{name}: exit={code} wall={wall}s", flush=True)

    # ---- Fase 2: lotes heuristicos, UM POR VEZ ------------------------------
    for name, cmd, out in batches:
        print(f"[fase 2] lote: {name}", flush=True)
        t0 = time.time()
        res = subprocess.run(cmd, cwd=REPO)
        wall = round(time.time() - t0, 1)
        record(name, out, res.returncode, wall)
        if res.returncode != 0:
            failures += 1
        print(f"{name}: exit={res.returncode} wall={wall}s", flush=True)

    print(f"campanha concluida: falhas={failures} (manifest: {manifest_path})")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
