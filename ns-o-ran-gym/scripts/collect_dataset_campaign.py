#!/usr/bin/env python3
"""Tier M dataset campaign driver (experiment-configs/dataset_plan.json).

Despacha a coleta de comportamento para treino offline em DUAS FASES
sequenciais, respeitando o numero maximo de simulacoes ns-3 simultaneas da
maquina (regra de memoria do AGENTS.md):

- Fase 1 (scripted: keep / random / random-seconds): um job por run via
  examples/collect_run.py, pool com --workers;
- Fase 2 (heuristicas ns-3: static / dynamic): UM lote por vez, cada um com
  --jobs igual a --workers, e seeds repartidas por tupla (runs_per_tuple) —
  o run_paper_baselines expande seeds x tuplas (cross product), entao passar
  todas as seeds com todas as tuplas multiplicaria o orcamento por 3.

Correcao de 27/11/2026 no limite de --workers. A validacao rejeitava qualquer
valor acima de 3 e encerrava com codigo 2 (erro de argumento). Esse limite vinha
do cenario antigo, em que cada simulacao crescia ate ~2,3 GB. No cenario
corrigido (trafficModel=5) o pico medido e de 0,63 a 1,04 GB por simulacao, e o
limite passou a ser 4. Naquele dia a cadeia religou a coleta com --workers 4, o
coletor recusou, e a maquina ficou 14 h parada. A cadeia hoje confere o fim da
coleta por conteudo (scripts/tier_m_progresso.py), nao pela saida deste
processo.

Retomavel: um job scripted so e pulado quando o run esta completo por conteudo
(run_is_complete: database.db E bsState.txt com >= 700 linhas); um run parcial
por queda de energia ou aborto do ns-3 e refeito. Os lotes heuristicos rodam sem
--force (o runner pula os ja completos). O manifest e escrito incrementalmente.
Um run que aborta com o mesmo defecto do ns-3 cai de novo na passada seguinte.
Use --dry-run para conferir antes de disparar.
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


def run_is_complete(run_dir: Path) -> bool:
    """Content-validated completeness (D8 fix, 10/11).

    Power outages left runs with a database.db but a truncated bsState.txt
    (106-204 lines) that the old database.db-existence check accepted as
    complete. A run is complete only if some uuid subfolder has both a
    database.db AND a bsState.txt with >= 700 data lines (full 10 s scenario).
    """
    try:
        for bs in run_dir.glob("*/bsState.txt"):
            with open(bs, "r") as handle:
                lines = sum(1 for _ in handle)
            if lines >= 700 and (bs.parent / "database.db").is_file():
                return True
    except OSError:
        pass
    return False


def has_completed_run(run_dir: Path) -> bool:
    """True if any uuid subfolder under run_dir is content-validated complete."""
    return run_is_complete(run_dir)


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
            "--skip-build",  # concurrent CMake/ninja is not safe (D8-class race)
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
            "--baselines", entry["policy"],  # runner accepts only the base policy name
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
    parser.add_argument("--workers", type=int, default=4,
                        help="Concurrent ns-3 simulations (max 4: memory rule).")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        # 4 e o limite medido no cenario corrigido (pico de 1,1 GB por simulacao;
        # decisao de 26/11/2026). O limite antigo era 3, do cenario uplink.
        parser.error("--workers must be between 1 and 4 (machine memory rule, AGENTS.md).")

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

    # Serial warm build BEFORE the pool: phase-1 jobs pass --skip-build, so the
    # executable must already exist (CMake cannot be regenerated concurrently).
    if scripted or batches:
        print("warm build serial (uma vez, antes do pool)...", flush=True)
        subprocess.run(["./ns3", "build"], cwd=str(REPO.parent / "ns-3-mmwave-oran"),
                       capture_output=True)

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
        code = res.returncode
        if code == 0 and not run_is_complete(out):
            # exit 0 with truncated bsState = partial run (crash/power loss);
            # do NOT accept as complete (D8 fix).
            code = 99
        return name, out, code, round(time.time() - t0, 1)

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
