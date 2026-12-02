#!/usr/bin/env python3
"""Progresso da coleta do Tier M, contado por conteúdo e não por saída de processo.

Um run conta como completo quando tem ``database.db`` e um ``bsState.txt`` com pelo menos
700 linhas (10 s de cenário). Imprime ``completos=N parciais=N planejados=N``; com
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--raiz", default="examples/output/dl_v2")
    ap.add_argument("--campo", choices=("completos", "parciais", "planejados"), default=None)
    args = ap.parse_args(argv)

    raiz = Path(args.raiz)
    planejados = 0
    if PLANO.is_file():
        planejados = int(json.loads(PLANO.read_text(encoding="utf-8")).get("runs_total", 0))
    completos = parciais = 0
    for bs in (raiz / "dataset_runs").glob("*/*/bsState.txt"):
        linhas = sum(1 for _ in bs.open(errors="replace"))
        if linhas >= 700 and (bs.parent / "database.db").is_file():
            completos += 1
        else:
            parciais += 1
    valores = {"completos": completos, "parciais": parciais, "planejados": planejados}
    if args.campo:
        print(valores[args.campo])
    else:
        print(" ".join(f"{k}={v}" for k, v in valores.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
