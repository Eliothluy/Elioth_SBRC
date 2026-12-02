#!/usr/bin/env python3
"""Vazão e latência por usuário e por rede, a partir dos arquivos crus de um run do ns-3.

Complementa `compare_runs.py`, que só tem a vazão por indicação e a latência média por
célula: aqui entram os arquivos de estatística de PDCP por UE-intervalo, onde existe
latência por usuário (`DlE2PdcpStats*.txt`, `UlE2PdcpStats*.txt`).

A tabela traz os dois sentidos porque nem todo run no disco tem o tráfego no sentido do
artigo: `trafficModel=4` instala as fontes nos UEs (uplink) e ali o downlink é só
feedback TCP; `trafficModel=5` é o downlink do artigo. A coluna `tráfego` diz qual
sentido domina nos traçados do run. `vazao_recompensa` é a vazão de downlink das células
NR que entra na Eq. (2).

Unidades: `delay` dos arquivos de PDCP em segundos; a latência vinda de `compare_runs`
(`DRB.PdcpSduDelayDl`) já está em ms (o ns-3 grava em 0,1 ms e o script converte).
Grupo de tráfego do UE: `u % 4` do scenario-three.cc, com IMSI = u + 1.

Uso:
    metricas_por_usuario.py                      # Tabela I (seed 555) + Always-On (5 seeds)
    metricas_por_usuario.py --run "Always-On=pasta" --run "Random=pasta" --output-dir saida
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for sub in ("src", "examples"):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))

from compare_runs import run_metrics  # noqa: E402
from nsoran.drl.real_data import load_scenario_config  # noqa: E402

CONFIG = REPO / "src/environments/scenario_configurations/paper_es_use_case.json"
EVAL_TAB_I = REPO / "examples/output/dl_v2/eval/tabela_i_tierM"
REAL_RUNS = REPO / "examples/output/dl_v2/baselines"
AGENTS = [("ppo_1", "PPO-1"), ("ppo_2", "PPO-2"), ("ppo_3", "PPO-3"),
          ("ppo_4", "PPO-4"), ("ppo_5", "PPO-5"), ("dqn", "DQN (REM+CQL)")]
EVAL_SEEDS = [555, 556, 557, 558, 559]
GRUPOS = {0: "TCP full-buffer 20 Mbps", 1: "UDP rajadas 20 Mbps",
          2: "TCP rajadas 750 kbps", 3: "TCP rajadas 150 kbps"}
N_UES = 63
# start end CellId IMSI RNTI LCID nTxPDUs TxBytes nRxPDUs RxBytes delay ...
COLS = (0, 1, 3, 6, 7, 8, 9, 10)
# De cada sentido entra um só arquivo. `DlE2PdcpStats.txt` e `DlE2PdcpStatsLte.txt` registram
# os mesmos bytes do mesmo UE-intervalo (conferido linha a linha: 254.140 nos dois para o UE 2
# a 20 Mbps); somá-los contaria o tráfego duas vezes. O segundo nome é só reserva.
ARQUIVOS = {"dl": ("DlE2PdcpStats.txt", "DlE2PdcpStatsLte.txt"),
            "ul": ("UlE2PdcpStats.txt", "UlE2PdcpStatsLte.txt")}
T9 = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}
# Orçamento de atraso de pacote do 5QI 9 (portadora padrão do simulador): 3GPP TS 23.501
# V19.9.0, Tabela 5.7.4-1; a cláusula 5.7.3.4 pede 98% dos pacotes dentro dele.
PDB_MS = 300.0
CAMPOS_UE = ["run", "imsi", "grupo", "dl_kbps", "dl_rx_kbps", "ul_tx_kbps", "ul_rx_kbps",
             "dl_atraso_ms", "ul_atraso_ms"]
QUARTIL = ("media", "mediana", "p5", "p95")


def quantil_ponderado(valores: np.ndarray, pesos: np.ndarray, q: float) -> float:
    """Quantil de uma amostra em que cada valor representa `pesos` pacotes."""
    ordem = np.argsort(valores)
    acumulado = np.cumsum(pesos[ordem])
    return float(valores[ordem][np.searchsorted(acumulado, q * acumulado[-1])])


def complete_run_dirs(parent: Path) -> list[Path]:
    """Pastas de run com database.db E bsState.txt com >= 700 linhas."""
    dirs = []
    for db in parent.glob("*/database.db"):
        state = db.parent / "bsState.txt"
        try:
            if state.is_file() and sum(1 for _ in state.open()) >= 700:
                dirs.append(db.parent)
        except OSError:
            continue
    return sorted(dirs)


def por_run(run_dir: Path) -> tuple[dict, list[dict]]:
    """Métricas de um run, a partir dos arquivos de PDCP por UE-intervalo."""
    dados = {}
    for sentido, (principal, reserva) in ARQUIVOS.items():
        caminho = run_dir / principal
        if not caminho.is_file() and (run_dir / reserva).is_file():
            caminho = run_dir / reserva
        if caminho.is_file():
            a = np.loadtxt(caminho, usecols=COLS, comments="%", ndmin=2)
            if a.size:
                dados[sentido] = a  # inicio, fim, imsi, n_tx, tx, n_rx, rx, atraso
    duracao = max(a[:, 1].max() for a in dados.values()) - min(a[:, 0].min() for a in dados.values())

    # por UE e por sentido: [tx, rx, atraso_ponderado_pelos_recebidos, n_rx]
    ue = {s: defaultdict(lambda: np.zeros(4)) for s in ("dl", "ul")}
    atraso = {"dl": [], "ul": []}
    pacotes = {"dl": [], "ul": []}  # PDUs recebidos em cada intervalo com atraso
    for sentido, a in dados.items():
        nrx = a[:, 5]
        linhas = np.column_stack([a[:, 4], a[:, 6], nrx * a[:, 7], nrx])
        for u, linha in zip(a[:, 2].astype(int), linhas):
            ue[sentido][int(u)] += linha
        com_rx = nrx > 0
        if com_rx.any():
            atraso[sentido].append(a[com_rx, 7])
            pacotes[sentido].append(nrx[com_rx])

    kbps = lambda b: b * 8.0 / duracao / 1e3  # noqa: E731
    m: dict = {"duracao_s": float(duracao)}
    for sentido in ("dl", "ul"):
        tx_ue, rx_ue, atraso_ue = np.zeros(N_UES), np.zeros(N_UES), []
        for u, v in ue[sentido].items():
            if 1 <= u <= N_UES:
                tx_ue[u - 1] = kbps(v[0])
                rx_ue[u - 1] = kbps(v[1])
                if v[3] > 0:
                    atraso_ue.append(1e3 * v[2] / v[3])
        atraso_ue = np.asarray(atraso_ue)
        juntado = 1e3 * np.concatenate(atraso[sentido]) if atraso[sentido] else np.array([])
        m[f"{sentido}_tx_Mbps"] = float(tx_ue.sum() / 1e3)
        m[f"{sentido}_rx_Mbps"] = float(rx_ue.sum() / 1e3)
        m[f"ues_com_trafego_{sentido}"] = int((tx_ue > 0).sum())
        for nome, serie in (("ue_kbps", tx_ue), ("rx_ue_kbps", rx_ue)):
            m[f"{sentido}_{nome}_media"] = float(serie.mean())
            m[f"{sentido}_{nome}_mediana"] = float(np.median(serie))
            m[f"{sentido}_{nome}_p5"] = float(np.percentile(serie, 5))
            m[f"{sentido}_{nome}_p95"] = float(np.percentile(serie, 95))
        for prefixo, serie in ((f"{sentido}_atraso_ue", atraso_ue), (f"{sentido}_atraso_ueint", juntado)):
            for nome, valor in (("mediana_ms", np.median), ("p95_ms", lambda x: np.percentile(x, 95)),
                                ("p99_ms", lambda x: np.percentile(x, 99)), ("max_ms", np.max)):
                m[f"{prefixo}_{nome}"] = float(valor(serie)) if serie.size else None
        # por pacote: cada intervalo pesa o número de PDUs que recebeu nele
        if juntado.size:
            pesos = np.concatenate(pacotes[sentido])
            m[f"{sentido}_atraso_pacote_p50_ms"] = quantil_ponderado(juntado, pesos, 0.50)
            m[f"{sentido}_atraso_pacote_p98_ms"] = quantil_ponderado(juntado, pesos, 0.98)
            m[f"{sentido}_pacotes_ate_pdb_pct"] = 100.0 * float(pesos[juntado <= PDB_MS].sum() / pesos.sum())

    mac = run_dir / "DlMacStats.txt"
    if mac.is_file():
        tb = np.loadtxt(mac, usecols=(7, 9), comments="%", ndmin=2)
        m["mac_Mbps"] = float(tb.sum() * 8.0 / duracao / 1e6)

    linhas = []
    for u in range(1, N_UES + 1):
        dl, ul = ue["dl"].get(u), ue["ul"].get(u)
        linhas.append({
            "imsi": u, "grupo": GRUPOS[(u - 1) % 4],
            "dl_kbps": kbps(dl[0]) if dl is not None else 0.0,
            "dl_rx_kbps": kbps(dl[1]) if dl is not None else 0.0,
            "ul_tx_kbps": kbps(ul[0]) if ul is not None else 0.0,
            "ul_rx_kbps": kbps(ul[1]) if ul is not None else 0.0,
            "dl_atraso_ms": 1e3 * dl[2] / dl[3] if dl is not None and dl[3] > 0 else None,
            "ul_atraso_ms": 1e3 * ul[2] / ul[3] if ul is not None and ul[3] > 0 else None,
        })
    return m, linhas


def medidas(run_dirs: list[Path], config: dict) -> tuple[dict, list[dict]]:
    """Agrega um ou mais runs (varias seeds do Always-On, por exemplo)."""
    base = run_metrics(run_dirs, config)
    por_usuario: list[dict] = []
    extra: dict[str, list] = defaultdict(list)
    for run_dir in run_dirs:
        m, linhas = por_run(run_dir)
        por_usuario.extend(linhas)
        for k, v in m.items():
            extra[k].append(v)
    out: dict = {
        "n": len(run_dirs),
        "energia_W": base["energy_mean"],
        # vazão que entra na Eq. (2): bytes por indicação de 100 ms
        "vazao_recompensa_BporInd": base["throughput_mean"],
        "vazao_recompensa_Mbps": base["throughput_mean"] * 8.0 / 0.1 / 1e6,
        "outagem_media": base["rlf_mean"],
        "outagem_max": base["rlf_max"],
        "bs_on": base["bs_on_mean"],
        "atraso_kpm_mediana_ms": base["pdcp_latency_median"],
        "atraso_kpm_p95_ms": base["pdcp_latency_p95"],
    }
    for k, v in extra.items():
        ok = [x for x in v if x is not None]
        out[k] = float(np.mean(ok)) if ok else None
        out[k + "_valores"] = v
    return out, por_usuario


def ic95(valores) -> float | None:
    valores = [v for v in valores if v is not None]
    if len(valores) < 2:
        return None
    return T9[min(len(valores), 5)] * float(np.std(valores, ddof=1)) / np.sqrt(len(valores))


def fmt(v, casas=1) -> str:
    return "—" if v is None else f"{v:.{casas}f}"


def fmt_ic(m: dict, chave: str, casas=1) -> str:
    """Média ± IC95 quando há mais de um run; só o valor quando há um."""
    if m.get(chave) is None:
        return "—"
    texto = fmt(m[chave], casas)
    meio = ic95(m.get(chave + "_valores", []))
    return texto if meio is None else f"{texto} ± {meio:.{casas}f}"


def separados(m: dict, prefixo: str, sufixos: tuple, casas=1) -> str:
    return " / ".join(fmt(m.get(f"{prefixo}_{s}"), casas) for s in sufixos)


def tabela_markdown(tabela: list[dict], por_ue: list[dict]) -> list[str]:
    linhas = [
        "# Vazão e latência por usuário e por rede", "",
        "Δ relativo à linha de referência. `tráfego` é o sentido que domina nos traçados de PDCP do run",
        "(UL = fontes nos UEs, `trafficModel=4`, downlink só com feedback TCP; DL = `trafficModel=5`,",
        "o sentido do artigo). Gerado por `metricas_por_usuario.py`.", "",
        "## Rede", "",
        "| política | runs | tráfego | energia (W) | economia (%) | vazão da recompensa: DL das células NR (Mbps) | Δ vazão (%) "
        "| DL PDCP enviado / recebido no UE (Mbps) | UL PDCP enviado / recebido (Mbps) | atraso KPM mediana / p95 (ms) "
        "| atraso DL por pacote: p50 / p98 (ms) | pacotes DL dentro do PDB de 300 ms (%) "
        "| outagem méd. / máx. (UEs) | UEs com tráfego DL / UL |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in tabela:
        linhas.append(
            f"| {m['rotulo']} | {m['n']} | {m['tráfego']} | {fmt_ic(m, 'energia_W')} | {m['economia_pct']:+.1f} | "
            f"{fmt_ic(m, 'vazao_recompensa_Mbps', 2)} | {m['delta_vazao_pct']:+.1f} | "
            f"{fmt_ic(m, 'dl_tx_Mbps', 2)} / {fmt_ic(m, 'dl_rx_Mbps', 2)} | "
            f"{fmt_ic(m, 'ul_tx_Mbps', 2)} / {fmt_ic(m, 'ul_rx_Mbps', 2)} | "
            f"{fmt_ic(m, 'atraso_kpm_mediana_ms')} / {fmt_ic(m, 'atraso_kpm_p95_ms')} | "
            f"{fmt_ic(m, 'dl_atraso_pacote_p50_ms')} / {fmt_ic(m, 'dl_atraso_pacote_p98_ms', 0)} | "
            f"{fmt_ic(m, 'dl_pacotes_ate_pdb_pct')} | "
            f"{fmt_ic(m, 'outagem_media', 2)} / {fmt_ic(m, 'outagem_max', 0)} | "
            f"{fmt_ic(m, 'ues_com_trafego_dl', 0)} / {fmt_ic(m, 'ues_com_trafego_ul', 0)} |")

    tres = ("mediana_ms", "p95_ms", "max_ms")
    linhas += [
        "", "## Por usuário (63 UEs, os sem tráfego contam como zero)", "",
        "| política | DL enviado por UE: média / mediana / p5 / p95 (kbps) "
        "| DL recebido por UE: média / mediana / p5 / p95 (kbps) "
        "| UL enviado por UE: média / mediana / p5 / p95 (kbps) "
        "| atraso DL por UE: mediana / p95 / máx. (ms) | atraso DL por UE-intervalo: mediana / p95 / p99 (ms) "
        "| atraso UL por UE: mediana / p95 / máx. (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in tabela:
        linhas.append(
            f"| {m['rotulo']} | {separados(m, 'dl_ue_kbps', QUARTIL, 0)} | "
            f"{separados(m, 'dl_rx_ue_kbps', QUARTIL, 0)} | {separados(m, 'ul_ue_kbps', QUARTIL, 0)} | "
            f"{separados(m, 'dl_atraso_ue', tres)} | {separados(m, 'dl_atraso_ueint', ('mediana_ms', 'p95_ms', 'p99_ms'))} | "
            f"{separados(m, 'ul_atraso_ue', tres)} |")

    linhas += [
        "", "## Por grupo de tráfego (média por UE)", "",
        "| política | grupo | UEs | DL enviado (kbps) | DL recebido (kbps) | UL enviado (kbps) | atraso DL por UE (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in tabela:
        grupo: dict[str, list] = defaultdict(list)
        for l in por_ue:
            if l["run"] == m["rotulo"]:
                grupo[l["grupo"]].append(l)
        for g in GRUPOS.values():
            v = grupo.get(g, [])
            if v:
                atrasos = [l["dl_atraso_ms"] for l in v if l["dl_atraso_ms"] is not None]
                linhas.append(
                    f"| {m['rotulo']} | {g} | {len(v) // m['n']} | "
                    f"{np.mean([l['dl_kbps'] for l in v]):.0f} | {np.mean([l['dl_rx_kbps'] for l in v]):.0f} | "
                    f"{np.mean([l['ul_tx_kbps'] for l in v]):.0f} | {np.mean(atrasos) if atrasos else float('nan'):.1f} |")
    return linhas


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", default=[], metavar="ROTULO=PASTA",
                    help="Pasta de run ou pasta com várias (repetível). Sem nenhuma, usa a Tabela I + Always-On.")
    ap.add_argument("--reference", default=None, help="Rótulo da linha de referência dos Δ.")
    ap.add_argument("--output-dir", default=str(REPO / "examples/output/dl_v2/metricas"))
    args = ap.parse_args(argv)
    config = load_scenario_config(CONFIG)

    if args.run:
        colunas = [(item.split("=", 1)[0], [Path(item.split("=", 1)[1])]) for item in args.run]
    else:
        colunas = [("Always-On (seed 555)", [REAL_RUNS / "always_on_seed555"]),
                   ("Always-On (5 seeds)", [REAL_RUNS / f"always_on_seed{s}" for s in EVAL_SEEDS])]
        colunas += [(rotulo, [EVAL_TAB_I / f"{pasta}_s0_r555"]) for pasta, rotulo in AGENTS]

    tabela: list[dict] = []
    por_ue: list[dict] = []
    for rotulo, pastas in colunas:
        dirs = sorted({d for p in pastas for d in complete_run_dirs(p)})
        if not dirs:
            print(f"sem run completo para {rotulo}", file=sys.stderr)
            continue
        m, linhas = medidas(dirs, config)
        m["rotulo"] = rotulo
        m["tráfego"] = "DL" if m["dl_tx_Mbps"] > m["ul_tx_Mbps"] else "UL"
        tabela.append(m)
        por_ue.extend({"run": rotulo, **l} for l in linhas)
    if not tabela:
        print("nenhum run completo encontrado", file=sys.stderr)
        return 1

    ref = next((m for m in tabela if m["rotulo"] == args.reference), None) if args.reference else None
    if ref is None:
        ref = next((m for m in tabela if "Always-On" in m["rotulo"] and m["n"] > 1), tabela[0])
    for m in tabela:
        m["economia_pct"] = 100.0 * (ref["energia_W"] - m["energia_W"]) / ref["energia_W"]
        m["delta_vazao_pct"] = (100.0 * (m["vazao_recompensa_BporInd"] - ref["vazao_recompensa_BporInd"])
                                / ref["vazao_recompensa_BporInd"])
        m["referencia"] = ref["rotulo"]

    saida = Path(args.output_dir)
    saida.mkdir(parents=True, exist_ok=True)
    chaves = ["rotulo", "tráfego", "referencia", "economia_pct", "delta_vazao_pct"] + [
        k for k in tabela[0] if k not in ("rotulo", "tráfego", "referencia") and not k.endswith("_valores")]
    with open(saida / "metricas_rede_e_por_usuario.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=chaves, extrasaction="ignore")
        w.writeheader()
        w.writerows(tabela)
    with open(saida / "metricas_por_ue.csv", "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=CAMPOS_UE)
        w.writeheader()
        w.writerows(por_ue)

    linhas = tabela_markdown(tabela, por_ue)
    (saida / "metricas_rede_e_por_usuario.md").write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("\n".join(linhas))
    print(f"\nArquivos em {saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
