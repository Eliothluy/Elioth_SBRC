#!/usr/bin/env python3
"""Compara dois runs do ns-3 (mesma política e seed) e diz se são idênticos.

Feito para a validação de uma correção no simulador: roda-se o mesmo job com o binário
antigo e com o novo e compara-se tudo o que entra nos resultados — estado das células,
KPMs por passo (tabela ``grafana``), KPMs por UE e célula (tabela ``du``), o atraso de
PDCP por UE e os traçados de PDCP por UE-intervalo.

Os carimbos de tempo gravados pelo ns-3 são de relógio de parede, então as linhas são
indexadas pela ordem da indicação, nunca pelo carimbo.

Uso (a partir de ns-o-ran-gym):
    compara_runs_ab.py <run A> <run B>
Exit 0 se idênticos em todas as fontes, 1 se alguma difere.
"""
from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

import numpy as np

DU_COLS = ("qosflowpdcppduvolumedl_filterueid", "rruprbuseddlueid", "tbtotnbrdlinitial64qamueid",
           "drbuethpdlueid", "tberrtotalnbrdl1ueid", "drbbuffersizeqosueid")
GRAFANA_COLS = ("throughput", "en_cons", "rlf", "on_cost", "reward")
LATENCIA = "DRB.PdcpSduDelayDl(cellAverageLatency)"


def indice_de_indicacao(tempos: list[int]) -> dict[int, int]:
    return {t: i for i, t in enumerate(sorted(set(tempos)))}


def ler_sqlite(run: Path, tabela: str, colunas: tuple[str, ...], chaves: tuple[str, ...]):
    """Linhas de uma tabela: (chaves ordenadas, valores). A primeira chave é o carimbo,
    trocado pelo índice da indicação."""
    caminho = run / "database.db"
    if not caminho.is_file():
        return None, None
    db = sqlite3.connect(caminho)
    try:
        linhas = db.execute(
            f"SELECT {', '.join(chaves + colunas)} FROM {tabela}"
        ).fetchall()
    except sqlite3.Error:
        return None, None
    finally:
        db.close()
    if not linhas:
        return None, None
    n_chaves = len(chaves)
    pos = indice_de_indicacao([l[0] for l in linhas])
    # chaves como texto: há linhas globais com chave nula (ex.: o bs_on da tabela grafana)
    registros = sorted(
        (
            (
                (f"{pos[l[0]]:07d}",)
                + tuple("" if x is None else str(x) for x in l[1:n_chaves]),
                [float(x) if x is not None else np.nan for x in l[n_chaves:]],
            )
            for l in linhas
        ),
        key=lambda r: r[0],
    )
    return [r[0] for r in registros], np.array([r[1] for r in registros])


def comparar_sqlite(a: Path, b: Path, tabela: str, colunas: tuple[str, ...], chaves: tuple[str, ...]) -> str:
    ka, va = ler_sqlite(a, tabela, colunas, chaves)
    kb, vb = ler_sqlite(b, tabela, colunas, chaves)
    if ka is None or kb is None:
        return "ausente em " + ("A" if ka is None else "B")
    if ka != kb:
        return f"DIFERENTES (linhas: A {len(ka)}, B {len(kb)})"
    nan_a, nan_b = np.isnan(va), np.isnan(vb)
    if not np.array_equal(nan_a, nan_b):
        return f"DIFERENTES ({int((nan_a != nan_b).sum())} células nulas em só um lado)"
    dif = np.abs(va - vb)
    dif[nan_a] = 0.0
    n_dif = int((dif > 0).sum())
    if n_dif == 0:
        return f"idênticos ({len(ka)} linhas)"
    return f"DIFERENTES ({n_dif} de {dif.size} células; maior diferença {dif.max():.6g})"


def comparar_bsstate(a: Path, b: Path) -> str:
    """`bsState.txt`: cabeçalho e, por linha, `0 <carimbo de parede> Id Estado`.
    Só Id e Estado (campos 3 e 4) são comparados."""

    def ler(p: Path):
        return [tuple(l.split()[2:4]) for l in p.read_text().splitlines()
                if l.strip() and not l.startswith("Timestamp")]

    pa, pb = a / "bsState.txt", b / "bsState.txt"
    if not (pa.is_file() and pb.is_file()):
        return "ausente"
    la, lb = ler(pa), ler(pb)
    if len(la) != len(lb):
        return f"DIFERENTES (linhas: A {len(la)}, B {len(lb)})"
    n_dif = sum(1 for x, y in zip(la, lb) if x != y)
    return f"idênticos ({len(la)} linhas)" if n_dif == 0 else f"DIFERENTES ({n_dif} de {len(la)} linhas)"


def comparar_latencia(a: Path, b: Path) -> str:
    """Atraso de PDCP por UE em `cu-up-cell-1.txt`, indexado pela indicação."""

    def ler(p: Path):
        caminho = p / "cu-up-cell-1.txt"
        if not caminho.is_file():
            return None
        with open(caminho, newline="", encoding="utf-8") as h:
            linhas = [(int(r["timestamp"]), r["ueImsiComplete"], r[LATENCIA]) for r in csv.DictReader(h)]
        pos = indice_de_indicacao([l[0] for l in linhas])
        return sorted((pos[l[0]], l[1], l[2]) for l in linhas)

    la, lb = ler(a), ler(b)
    if la is None or lb is None:
        return "ausente"
    if len(la) != len(lb) or any(x[:2] != y[:2] for x, y in zip(la, lb)):
        return f"DIFERENTES (linhas: A {len(la)}, B {len(lb)})"
    n_dif = sum(1 for x, y in zip(la, lb) if x[2] != y[2])
    return f"idênticos ({len(la)} linhas)" if n_dif == 0 else f"DIFERENTES ({n_dif} de {len(la)} linhas)"


def comparar_pdcp(a: Path, b: Path, nome: str) -> str:
    """Traçado de PDCP por UE-intervalo: início, IMSI, TxBytes, RxBytes e atraso."""
    pa, pb = a / nome, b / nome
    if not (pa.is_file() and pb.is_file()):
        return "ausente"
    try:
        xa = np.loadtxt(pa, usecols=(0, 3, 7, 9, 10), comments="%", ndmin=2)
        xb = np.loadtxt(pb, usecols=(0, 3, 7, 9, 10), comments="%", ndmin=2)
    except ValueError:
        return "ilegível"
    if xa.shape != xb.shape:
        return f"DIFERENTES (linhas: A {len(xa)}, B {len(xb)})"
    dif = np.abs(xa - xb).max() if xa.size else 0.0
    return f"idênticos ({len(xa)} linhas)" if dif == 0 else f"DIFERENTES (maior diferença {dif:.6g})"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_a")
    ap.add_argument("run_b")
    args = ap.parse_args(argv)
    a, b = Path(args.run_a), Path(args.run_b)

    testes = {
        "bsState.txt (Id, Estado por passo)": comparar_bsstate(a, b),
        "grafana (KPMs por passo + recompensa)": comparar_sqlite(a, b, "grafana", GRAFANA_COLS, ("timestamp", "step", "ueimsicomplete")),
        "du (KPMs por UE e célula NR)": comparar_sqlite(a, b, "du", DU_COLS, ("timestamp", "nrcellid", "ueimsicomplete")),
        "cu-up-cell-1.txt (atraso PDCP por UE)": comparar_latencia(a, b),
        "DlE2PdcpStats.txt (início, IMSI, TX, RX, atraso)": comparar_pdcp(a, b, "DlE2PdcpStats.txt"),
        "UlE2PdcpStats.txt (início, IMSI, TX, RX, atraso)": comparar_pdcp(a, b, "UlE2PdcpStats.txt"),
    }
    print(f"A = {a}\nB = {b}\n")
    for nome, resultado in testes.items():
        print(f"  {nome:46s} {resultado}")
    diferentes = [n for n, r in testes.items() if r.startswith("DIFERENTES")]
    ausentes = [n for n, r in testes.items() if "ausente" in r]
    if diferentes:
        print(f"\nDIFERENTES — {len(diferentes)} de {len(testes)} fontes com diferença")
        return 1
    print("\nIDÊNTICOS" + (f" em todas as {len(testes)} fontes" if not ausentes else f" nas fontes presentes; ausentes: {len(ausentes)}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
