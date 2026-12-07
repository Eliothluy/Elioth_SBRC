#!/usr/bin/env python3
"""Progresso da coleta do Tier M, contado por conteúdo e não por saída de processo.

Um job único conta como completo quando ao menos uma subpasta de execução possui
``database.db`` e um ``bsState.txt`` com pelo menos 700 linhas (10 s de cenário),
cobrindo tanto runs da Fase 1 (profundidade 2: ``dataset_runs/<job>/<uuid>/``) quanto
da Fase 2 (profundidade 3: ``dataset_runs/<grupo>/<job>/<uuid>/``, ex.: ``static``,
``dynamic``, ``*_xi*``). Imprime ``completos=N parciais=N planejados=N``; com
``--campo completos`` (ou ``parciais``, ``planejados``) imprime só o número.

Uso (a partir de ns-o-ran-gym): tier_m_progresso.py [--raiz examples/output/dl_v2] [--campo NOME]
Exit 0 sempre; o chamador decide o limiar.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PLANO = REPO.parent / "experiment-configs" / "dataset_plan.json"


def contar_progresso(raiz: Path, plano: Path = PLANO) -> dict[str, int]:
    """Conta jobs únicos completos e parciais sob ``raiz/dataset_runs``."""
    planejados = 0
    if plano.is_file():
        planejados = int(json.loads(plano.read_text(encoding="utf-8")).get("runs_total", 0))

    dataset_dir = raiz / "dataset_runs"
    jobs_ok: dict[Path, bool] = {}
    if dataset_dir.is_dir():
        for bs in sorted(dataset_dir.rglob("bsState.txt")):
            if any(part.startswith("_") for part in bs.relative_to(dataset_dir).parts):
                continue
            with bs.open(errors="replace") as fh:
                linhas = sum(1 for _ in fh)
            completo = linhas >= 700 and (bs.parent / "database.db").is_file()
            job_dir = bs.parent.parent
            jobs_ok[job_dir] = jobs_ok.get(job_dir, False) or completo

    completos = sum(1 for ok in jobs_ok.values() if ok)
    parciais = sum(1 for ok in jobs_ok.values() if not ok)
    return {"completos": completos, "parciais": parciais, "planejados": planejados}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raiz", default="examples/output/dl_v2")
    ap.add_argument("--campo", choices=("completos", "parciais", "planejados"), default=None)
    args = ap.parse_args(argv)

    valores = contar_progresso(Path(args.raiz))
    if args.campo:
        print(valores[args.campo])
    else:
        print(" ".join(f"{k}={v}" for k, v in valores.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
