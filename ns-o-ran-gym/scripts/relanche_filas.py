#!/usr/bin/env python3
"""Filas de avaliação ao vivo da cadeia do cenário corrigido.

Uso: relanche_filas.py {tabela-i,cmdp} [raiz]

Escreve ``<raiz>/fila_tabela_i.txt`` ou ``<raiz>/fila_cmdp.txt``; cada linha tem
``<script de examples/>|<best_model.pt>|<pasta de saída>|<seed de avaliação>`` e a ordem é
a de prioridade (dá para parar depois de qualquer lote):

* ``tabela-i``: 6 agentes, seed de treino 0 × seeds de avaliação 555–559 (30), depois
  seeds de treino 1 e 2 × avaliação 555 (12).
* ``cmdp``: piso primário com λ ∈ {0; 0,5; 1; 2; 5; 10} — seed de treino 0 × avaliação
  555 (6), depois × 556–559 (24) e seeds 1 e 2 × 555 (12); por fim os outros dois pisos,
  seed de treino 0 × avaliação 555 (12). Os pisos vêm de ``sla_values.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RAIZ = Path("examples/output/dl_v2")
AGENTES = [("ppo_1.py", "ppo_1"), ("ppo_2.py", "ppo_2"), ("ppo_3.py", "ppo_3"),
           ("ppo_4.py", "ppo_4"), ("ppo_5.py", "ppo_5"), ("dqn.py", "dqn")]
LAMBDAS = ["0", "0.5", "1", "2", "5", "10"]
LAMBDAS_PRIM = ["0", "0.02", "0.05", "0.1", "0.2", "0.5", "1", "2", "5"]
LAMBDAS_PRIM_5SEEDS = ["0", "0.05", "0.1", "0.2", "0.5", "1", "5"]


def fila_tabela_i(raiz: Path) -> list[str]:
    linhas = []
    for eseed in (555, 556, 557, 558, 559):
        for script, nome in AGENTES:
            linhas.append(f"{script}|{raiz}/training/tabela_i_tierM/{nome}/s0/best_model.pt|"
                          f"{raiz}/eval/tabela_i_tierM/{nome}_s0_r{eseed}|{eseed}")
    for tseed in (1, 2):
        for script, nome in AGENTES:
            linhas.append(f"{script}|{raiz}/training/tabela_i_tierM/{nome}/s{tseed}/best_model.pt|"
                          f"{raiz}/eval/tabela_i_tierM/{nome}_s{tseed}_r555|555")
    return linhas


def fila_cmdp(raiz: Path) -> list[str]:
    sla = json.loads((raiz / "sla_values.json").read_text(encoding="utf-8"))
    pisos = sla["pisos_vazao_BporInd"]
    primario = pisos[f"{sla['delta_primario']:g}"]
    ordem = [primario] + [p for p in pisos.values() if p != primario]

    def job(tau: str, lam: str, tseed: int, eseed: int) -> str:
        modelo = f"{raiz}/training/cmdp_final/tau{tau}/PPO-2_lambda{lam}_s{tseed}/best_model.pt"
        saida = f"{raiz}/eval/cmdp_live/tau{tau}_lam{lam}_s{tseed}_r{eseed}"
        return f"ppo_2.py|{modelo}|{saida}|{eseed}"

    def special_job(tau: str, tag: str, tseed: int, eseed: int) -> str:
        modelo = f"{raiz}/training/cmdp_final/tau{tau}/PPO-2_{tag}_s{tseed}/best_model.pt"
        saida = f"{raiz}/eval/cmdp_live/tau{tau}_{tag}_s{tseed}_r{eseed}"
        return f"ppo_2.py|{modelo}|{saida}|{eseed}"

    linhas = []
    # 1. Prioridade maxima: Safe-IQL e Soft Barrier no piso primario
    for tag in ("safe_iql", "barrier"):
        linhas += [special_job(primario, tag, 0, eseed) for eseed in (555, 556, 557, 558, 559)]
        linhas += [special_job(primario, tag, tseed, 555) for tseed in (1, 2)]

    # 2. Grade fina + grossa no piso primario
    linhas += [job(primario, lam, 0, 555) for lam in LAMBDAS_PRIM]
    linhas += [job(primario, lam, 0, eseed) for eseed in (556, 557, 558, 559) for lam in LAMBDAS_PRIM_5SEEDS]
    linhas += [job(primario, lam, tseed, 555) for tseed in (1, 2) for lam in LAMBDAS_PRIM]

    # 3. Pisos secundarios
    for tau in ordem[1:]:
        linhas += [job(tau, lam, 0, 555) for lam in LAMBDAS]
    return linhas


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in ("tabela-i", "cmdp"):
        print(__doc__)
        return 2
    raiz = Path(argv[2]) if len(argv) > 2 else RAIZ
    linhas = fila_tabela_i(raiz) if argv[1] == "tabela-i" else fila_cmdp(raiz)
    saida = raiz / ("fila_tabela_i.txt" if argv[1] == "tabela-i" else "fila_cmdp.txt")
    saida.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"{len(linhas)} avaliações -> {saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
