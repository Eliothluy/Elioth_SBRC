#!/usr/bin/env python3
"""Auditoria independente dos runs de linha de base do cenário corrigido (trafficModel=5).

Lê apenas os arquivos crus de cada pasta de run (bsState.txt, du-cell-*.txt,
cu-cp-cell-*.txt, cu-up-cell-*.txt, DlE2PdcpStats.txt) e o database.db (somente leitura).
NÃO importa compare_runs.py nem o ambiente: toda a métrica é recalculada aqui.

Uso (a partir de ns-o-ran-gym):
    .venv/bin/python /mnt/legitbet/elioth_sbrc/analysis/verificacao_dl/audita_runs.py
"""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RAIZ = Path("examples/output/dl_v2/baselines")
SAIDA = Path("/mnt/legitbet/elioth_sbrc/analysis/verificacao_dl")
CELLS = [2, 3, 4, 5, 6, 7, 8]
PERIODO_MS = 100

# Modelo EARTH "D1" do projeto (es_env.DEFAULT_POWER_MODEL), para reproduzir a energia.
P0, PMAX, DELTAP, PSLEEP = 130.0, 20.0, 4.7, 75.0


def read_bs_state(path: Path) -> dict[int, dict[int, int]]:
    """{unix_ts: {cell: 1/0}} e a lista ordenada de tempos de simulação."""
    estados: dict[int, dict[int, int]] = {}
    with path.open() as handle:
        linhas = [l.split() for l in handle if l.strip()][1:]
    for sim_s, unix, cell, state in linhas:
        estados.setdefault(int(unix), {})[int(cell)] = int(state)
    return estados


def read_csv_rows(path: Path):
    with path.open(newline="") as handle:
        yield from csv.DictReader(handle)


def audit_run(run_dir: Path, rotulo: str, politica: str, tupla, seed: int) -> dict:
    out: dict = {"run": rotulo, "policy": politica, "tuple": tupla, "seed": seed,
                 "run_dir": str(run_dir)}

    # ---------------- bsState ----------------
    bs = read_bs_state(run_dir / "bsState.txt")
    bs_ts = sorted(bs)
    bs_on = {t: sum(bs[t].get(c, 1) for c in CELLS) for t in bs_ts}
    out["bsstate_timestamps"] = len(bs_ts)
    out["bsstate_rows"] = sum(len(v) for v in bs.values())
    out["bsstate_span_s"] = (bs_ts[-1] - bs_ts[0]) / 1000.0
    out["bs_on_min"] = min(bs_on.values())
    out["bs_on_max"] = max(bs_on.values())
    # mudanças de estado ao longo do run
    mudancas = defaultdict(int)  # cell -> número de transições
    estados_por_t = {t: "".join(str(bs[t].get(c, 1)) for c in CELLS) for t in bs_ts}
    for a, b in zip(bs_ts, bs_ts[1:]):
        for i, c in enumerate(CELLS):
            if estados_por_t[a][i] != estados_por_t[b][i]:
                mudancas[c] += 1
    out["bs_transitions_per_cell"] = {c: mudancas.get(c, 0) for c in CELLS}
    out["bs_transitions_total"] = sum(mudancas.values())
    out["bs_on_by_second"] = {int((t - bs_ts[0]) / 1000): bs_on[t] for t in bs_ts}

    # ---------------- KPM: DU / CU-CP / CU-UP ----------------
    du: dict[int, dict[int, dict]] = defaultdict(dict)   # ts -> cell -> agregado
    du_ue: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    cp: dict[int, dict[int, list]] = defaultdict(lambda: defaultdict(list))  # ts -> cell -> [(imsi, sinr)]
    inconsistente = 0
    for c in CELLS:
        for row in read_csv_rows(run_dir / f"du-cell-{c}.txt"):
            ts = int(row["timestamp"])
            cell = int(row["nrCellId"])
            if cell != c:
                inconsistente += 1
            nivel_celula = (
                row["TB.TotNbrDl.1"], row["TB.TotNbrDlInitial"], row["TB.TotNbrDlInitial.Qpsk"],
                row["TB.TotNbrDlInitial.16Qam"], row["TB.TotNbrDlInitial.64Qam"],
                row["RRU.PrbUsedDl"], row["TB.ErrTotalNbrDl.1"], row["QosFlow.PdcpPduVolumeDL_Filter"],
                row["DRB.BufferSize.Qos"], row["DRB.MeanActiveUeDl"],
            )
            if cell in du[ts]:
                if du[ts][cell] != nivel_celula:
                    inconsistente += 1
            else:
                du[ts][cell] = nivel_celula
            du_ue[ts][cell].append((
                int(float(row["TB.TotNbrDl.1.UEID"] or 0)),
                float(row["QosFlow.PdcpPduVolumeDL_Filter.UEID"] or 0),
                float(row["RRU.PrbUsedDl.UEID"] or 0),
                int(float(row["TB.TotNbrDlInitial.64Qam.UEID"] or 0)),
                int(float(row["TB.ErrTotalNbrDl.1.UEID"] or 0)),
                int(row["DRB.BufferSize.Qos.UEID"] or 0),
            ))
        for row in read_csv_rows(run_dir / f"cu-cp-cell-{c}.txt"):
            ts = int(row["timestamp"])
            cp[ts][c].append((int(row["ueImsiComplete"]), float(row["L3 serving SINR"])))
    out["du_cell_level_inconsistencies"] = inconsistente

    ts_du = sorted(du)
    out["du_timestamps"] = len(ts_du)
    out["du_first_rel_ms"] = ts_du[0] - bs_ts[0]
    out["du_last_rel_ms"] = ts_du[-1] - bs_ts[0]
    out["cp_timestamps"] = len(cp)
    out["cp_ts_equal_du_ts"] = sorted(cp) == ts_du

    # Indicações = timestamps do KPM; estado da célula no mesmo instante (bsState tem o mesmo relógio).
    # O estado aplicado em t vale durante (t, t+100ms]; o KPM em t descreve (t-100ms, t].
    por_ind = []
    for ts in ts_du:
        est = bs.get(ts, {})
        lig = {c: est.get(c, 1) for c in CELLS}
        thr = 0.0
        e_earth = 0.0
        e_proxy = 0.0
        rlf = 0
        ues_nr = 0
        ligadas_sem_ue = []
        desligadas_com_ue = []
        fila_total = 0
        fila_max_cel = 0
        tb_total = 0
        retx_total = 0
        vol_ue_soma = 0.0
        ue_vol_vs_celula = []
        for c in CELLS:
            d = du[ts].get(c)
            n_ue = len(du_ue[ts].get(c, []))
            ues_nr += n_ue
            if lig[c] == 1 and n_ue == 0:
                ligadas_sem_ue.append(c)
            if lig[c] == 0 and n_ue > 0:
                desligadas_com_ue.append(c)
            prb = float(d[5]) if d else 0.0
            volume = float(d[7]) if d else 0.0
            thr += volume
            tb_total += int(float(d[0])) if d else 0
            retx_total += int(float(d[6])) if d else 0
            if lig[c] == 1:
                e_earth += P0 + DELTAP * PMAX * min(prb / 139.0, 1.0)
                e_proxy += (float(d[0]) if d else 0.0) * 1.0
            else:
                e_earth += PSLEEP
            fila_c = int(float(d[8])) if d else 0
            fila_total += fila_c
            fila_max_cel = max(fila_max_cel, fila_c)
            soma_ue = sum(x[1] for x in du_ue[ts].get(c, []))
            vol_ue_soma += soma_ue
            if d is not None:
                ue_vol_vs_celula.append(soma_ue - volume)
            sinrs = [s for _, s in cp[ts].get(c, [])]
            rlf += sum(1 for s in sinrs if s < -5.0)
        por_ind.append({
            "t_ms": ts - bs_ts[0], "bs_on": sum(lig.values()), "throughput": thr,
            "e_earth": e_earth, "e_proxy": e_proxy, "rlf": rlf, "ues_nr": ues_nr,
            "on_no_ue": len(ligadas_sem_ue), "off_with_ue": len(desligadas_com_ue),
            "fila_total": fila_total, "fila_max_cel": fila_max_cel,
            "tb_total": tb_total, "retx_total": retx_total,
            "ue_vol_minus_cell_vol": float(np.sum(ue_vol_vs_celula)),
        })

    t = np.array([x["t_ms"] for x in por_ind])
    thr = np.array([x["throughput"] for x in por_ind])
    out["indications"] = len(por_ind)
    out["throughput_mean"] = float(thr.mean())
    out["throughput_Mbps"] = float(thr.mean() * 8 / 0.1 / 1e6)
    out["e_earth_mean"] = float(np.mean([x["e_earth"] for x in por_ind]))
    out["e_proxy_mean"] = float(np.mean([x["e_proxy"] for x in por_ind]))
    out["rlf_mean"] = float(np.mean([x["rlf"] for x in por_ind]))
    out["rlf_max"] = int(max(x["rlf"] for x in por_ind))
    out["bs_on_mean_kpm"] = float(np.mean([x["bs_on"] for x in por_ind]))
    out["ues_nr_mean"] = float(np.mean([x["ues_nr"] for x in por_ind]))
    out["ues_nr_min"] = int(min(x["ues_nr"] for x in por_ind))
    out["on_cell_without_ue_indications"] = int(sum(1 for x in por_ind if x["on_no_ue"] > 0))
    out["off_cell_with_ue_indications"] = int(sum(1 for x in por_ind if x["off_with_ue"] > 0))
    out["off_cell_with_ue_ue_max"] = int(max(
        (sum(len(du_ue[ts].get(c, [])) for c in CELLS if bs.get(ts, {}).get(c, 1) == 0) for ts in ts_du),
        default=0))
    out["fila_total_max"] = int(max(x["fila_total"] for x in por_ind))
    out["fila_total_mean_last5s"] = float(np.mean([x["fila_total"] for x in por_ind if x["t_ms"] > 5000]))
    out["fila_total_mean_first5s"] = float(np.mean([x["fila_total"] for x in por_ind if x["t_ms"] <= 5000]))
    out["fila_by_second"] = {int(tt / 1000): float(v) for tt, v in zip(
        np.arange(0, 10000, 1000),
        [np.mean([x["fila_total"] for x in por_ind if lo < x["t_ms"] <= lo + 1000]) for lo in range(0, 10000, 1000)])}
    out["tb_retx_fraction"] = float(sum(x["retx_total"] for x in por_ind) / max(1, sum(x["tb_total"] for x in por_ind)))
    out["ue_vol_minus_cell_vol_absmax"] = float(np.max(np.abs([x["ue_vol_minus_cell_vol"] for x in por_ind])))
    out["throughput_by_second"] = {int(tt / 1000): float(v) for tt, v in zip(
        np.arange(0, 10000, 1000),
        [np.mean([x["throughput"] for x in por_ind if lo < x["t_ms"] <= lo + 1000]) for lo in range(0, 10000, 1000)])}
    out["rlf_by_second"] = {int(tt / 1000): float(v) for tt, v in zip(
        np.arange(0, 10000, 1000),
        [np.mean([x["rlf"] for x in por_ind if lo < x["t_ms"] <= lo + 1000]) for lo in range(0, 10000, 1000)])}
    out["ues_nr_by_second"] = {int(tt / 1000): float(v) for tt, v in zip(
        np.arange(0, 10000, 1000),
        [np.mean([x["ues_nr"] for x in por_ind if lo < x["t_ms"] <= lo + 1000]) for lo in range(0, 10000, 1000)])}
    out["per_cell_throughput_mean"] = {
        str(c): float(np.mean([(float(du[ts][c][7]) if c in du[ts] else 0.0) for ts in ts_du])) for c in CELLS}
    out["per_cell_ue_mean"] = {
        str(c): float(np.mean([len(du_ue[ts].get(c, [])) for ts in ts_du])) for c in CELLS}
    out["per_cell_nonzero_indications"] = {
        str(c): int(sum(1 for ts in ts_du if c in du[ts] and float(du[ts][c][7]) > 0)) for c in CELLS}
    out["per_cell_nonzero_prb_indications"] = {
        str(c): int(sum(1 for ts in ts_du if c in du[ts] and float(du[ts][c][5]) > 0)) for c in CELLS}

    # ---------------- CU-UP do LTE eNB (PDCP) ----------------
    lat_cel = []
    nr_kbit = 0.0
    lte_kbit = 0.0
    tx_kbit = 0.0
    ues_cu_up = []
    vazios_gnb = 0
    linhas_gnb = 0
    with (run_dir / "cu-up-cell-1.txt").open(newline="") as handle:
        for row in csv.DictReader(handle):
            lat_cel.append(float(row["DRB.PdcpSduDelayDl(cellAverageLatency)"]))
            nr_kbit += float(row["QosFlow.PdcpPduVolumeDL_Filter.UEID(txPdcpPduBytesNrRlc)"] or 0)
            lte_kbit += float(row["txPdcpPduBytesLteRlc"] or 0)
            tx_kbit += float(row["DRB.PdcpSduVolumeDl_Filter.UEID(txBytes)"] or 0)
    lat_cel = 0.1 * np.asarray(lat_cel)  # 0.1 ms -> ms
    out["pdcp_cellavg_median_ms"] = float(np.median(lat_cel))
    out["pdcp_cellavg_p95_ms"] = float(np.percentile(lat_cel, 95))
    dur = len(ts_du) * 0.1
    out["pdcp_tx_Mbps"] = float(tx_kbit / dur / 1e3)
    out["pdcp_nr_leg_Mbps"] = float(nr_kbit / dur / 1e3)
    out["pdcp_lte_leg_Mbps"] = float(lte_kbit / dur / 1e3)
    for c in CELLS:
        p = run_dir / f"cu-up-cell-{c}.txt"
        if p.is_file():
            with p.open(newline="") as handle:
                for row in csv.DictReader(handle):
                    linhas_gnb += 1
                    if row["DRB.PdcpSduVolumeDl_Filter.UEID(txBytes)"].strip() == "":
                        vazios_gnb += 1
    out["gnb_cuup_rows"] = linhas_gnb
    out["gnb_cuup_rows_empty"] = vazios_gnb

    # ---------------- PDCP por UE-intervalo (um arquivo só) ----------------
    cam = run_dir / "DlE2PdcpStats.txt"
    # colunas: 0 start, 1 end, 2 CellId, 3 IMSI, 6 nTxPDUs, 7 TxBytes, 8 nRxPDUs, 9 RxBytes,
    #          10 delay (média, s), 11 stdDev, 12 min, 13 max
    a = np.loadtxt(cam, usecols=(0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13), comments="%", ndmin=2)
    inicio, fim, cella, imsi, ntx, tx, nrx, rx, dmean, dstd, dmin, dmax = a.T
    nrx_i = nrx.astype(np.int64)
    com = nrx_i > 0
    pesos = nrx_i[com]
    dentro_estimado = 100.0 * pesos[dmean[com] * 1e3 <= 300.0].sum() / pesos.sum()
    dentro_min = 100.0 * pesos[dmax[com] * 1e3 <= 300.0].sum() / pesos.sum()
    dentro_max = 100.0 * pesos[dmin[com] * 1e3 <= 300.0].sum() / pesos.sum()
    out["dl_pdcp_tx_Mbps"] = float(tx.sum() * 8 / dur / 1e6)
    out["dl_pdcp_rx_Mbps"] = float(rx.sum() * 8 / dur / 1e6)
    out["dl_pdcp_rx_over_tx"] = float(rx.sum() / tx.sum()) if tx.sum() else None
    out["dl_pdu_rx_over_tx"] = float(nrx.sum() / ntx.sum()) if ntx.sum() else None
    out["dl_pkt_within_pdb_mean_pct"] = float(dentro_estimado)
    out["dl_pkt_within_pdb_lower_pct"] = float(dentro_min)
    out["dl_pkt_within_pdb_upper_pct"] = float(dentro_max)
    ordem = np.argsort(dmean[com] * 1e3)
    acum = np.cumsum(pesos[ordem])
    out["dl_pkt_p50_ms"] = float(dmean[com][ordem][np.searchsorted(acum, 0.5 * acum[-1])] * 1e3)
    out["dl_pkt_p98_ms"] = float(dmean[com][ordem][np.searchsorted(acum, 0.98 * acum[-1])] * 1e3)
    out["dl_pkt_p99_ms"] = float(dmean[com][ordem][np.searchsorted(acum, 0.99 * acum[-1])] * 1e3)
    # por grupo de tráfego (IMSI = u+1; grupo = u % 4)
    grupos = {}
    for g in range(4):
        m = ((imsi - 1) % 4 == g)
        n_ue = len(np.unique(imsi[m]))
        grupos[g] = {
            "ues": int(n_ue),
            "tx_Mbps": float(tx[m].sum() * 8 / dur / 1e6),
            "rx_Mbps": float(rx[m].sum() * 8 / dur / 1e6),
            "tx_kbps_por_ue": float(tx[m].sum() * 8 / dur / 1e3 / n_ue),
            "rx_kbps_por_ue": float(rx[m].sum() * 8 / dur / 1e3 / n_ue),
            "tx_pdu": int(ntx[m].sum()), "rx_pdu": int(nrx[m].sum()),
        }
    out["grupos"] = grupos
    del a

    # ---------------- database.db (somente leitura) ----------------
    try:
        con = sqlite3.connect(f"file:{run_dir / 'database.db'}?mode=ro", uri=True)
        tabelas = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        out["db_tables"] = {tb: con.execute(f"SELECT COUNT(*) FROM {tb}").fetchone()[0] for tb in tabelas}
        ts_cp = {r[0] for r in con.execute("SELECT DISTINCT timestamp FROM gnb_cu_cp")}
        ts_du_db = {r[0] for r in con.execute("SELECT DISTINCT timestamp FROM du")}
        out["db_cp_ts"] = len(ts_cp)
        out["db_du_ts"] = len(ts_du_db)
        out["db_cp_ts_missing_in_du"] = len(ts_cp - ts_du_db)
        # inner join gnb_cu_cp x du por (timestamp, imsi): quantas linhas de cu-cp encontram par?
        n_join = con.execute(
            "SELECT COUNT(*) FROM gnb_cu_cp g JOIN du d ON g.timestamp = d.timestamp "
            "AND g.ueImsiComplete = d.ueImsiComplete").fetchone()[0]
        n_cp = con.execute("SELECT COUNT(*) FROM gnb_cu_cp").fetchone()[0]
        out["db_cp_rows"] = n_cp
        out["db_cp_rows_joined"] = n_join
        # linhas do cu-cp com SINR nulo
        out["db_cp_sinr_null"] = con.execute(
            "SELECT COUNT(*) FROM gnb_cu_cp WHERE \"L3 serving SINR\" IS NULL").fetchone()[0]
        out["db_gnb_cuup_nonnull_lat"] = con.execute(
            "SELECT COUNT(*) FROM gnb_cu_up WHERE \"DRB.PdcpSduDelayDl(cellAverageLatency)\" IS NOT NULL").fetchone()[0]
        out["db_grafana_rows"] = con.execute("SELECT COUNT(*) FROM grafana").fetchone()[0]
        con.close()
    except sqlite3.Error as erro:
        out["db_error"] = repr(erro)

    out["por_indicacao"] = por_ind
    return out


def main() -> int:
    manifest = json.loads((RAIZ / "manifest.json").read_text())
    resultados = []
    for job in manifest["jobs"]:
        run_dirs = job.get("run_dirs") or []
        if not run_dirs:
            continue
        rd = Path(run_dirs[-1])
        res = audit_run(rd, job["name"], job["policy"], job.get("tuple"), job["seed"])
        res["status_manifest"] = job.get("status")
        resultados.append(res)
        print(f"{job['name']:<28} {job.get('status'):<8} ind={res['indications']:>3} "
              f"thr={res['throughput_mean']:>10.0f} E={res['e_earth_mean']:>7.1f} rlf={res['rlf_mean']:>5.2f} "
              f"on={res['bs_on_mean_kpm']:>4.2f} uesNR={res['ues_nr_mean']:>5.1f} "
              f"pdb={res['dl_pkt_within_pdb_mean_pct']:>5.1f}% [{res['dl_pkt_within_pdb_lower_pct']:>5.1f},{res['dl_pkt_within_pdb_upper_pct']:>5.1f}]",
              flush=True)
    (SAIDA / "audita_runs.json").write_text(json.dumps(resultados, indent=1))
    print("ok:", SAIDA / "audita_runs.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
