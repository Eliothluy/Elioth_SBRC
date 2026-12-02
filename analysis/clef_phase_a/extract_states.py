"""Phase A (clef-flash): extract 10 real states from the always_on_seed555 run.

Replicates ``cell_kpis_from_dataframe`` (es_env.py) on the raw datalake with
plain SQL + Python, so no pandas and no import of the main venv is needed.
Aggregation rules mirrored from src/environments/es_env.py:

- UE-level rows from ``du`` INNER JOIN ``gnb_cu_cp`` on (timestamp, ueImsiComplete)
  (the same shape ``read_kpms(UE_KPMS)`` produces; fallback one period, then DU-only).
- Cell counters collapsed with "max" (cell-wide values repeated per UE row);
  if a cell-wide counter sums to 0, fall back to the ".UEID" sum.
- RLF = unique UEs with min serving SINR < -5 dB; total_ues = unique UEs per cell.
- Energy = EARTH macro watts model D1: P_on = P0 + delta_p * P_max * (PRB/139),
  P_off = 75 W.
- Per-cell PDCP latency from ``gnb_cu_up.DRB.PdcpSduDelayDl(cellAverageLatency)``
  (mean and p95 over the UEs of the cell) + global p95.

Output: analysis/clef_phase_a/states_alwayson_seed555.json  (10 states).
"""
import json
import math
import sqlite3
from pathlib import Path

DB = Path("/mnt/legitbet/elioth_sbrc/ns-o-ran-gym/examples/output/real_runs/"
          "always_on_seed555/eb9662d9-f7f3-48d0-8fd2-17a3cecf1f84/database.db")
OUT = Path("/mnt/legitbet/elioth_sbrc/analysis/clef_phase_a/states_alwayson_seed555.json")

CELL_IDS = [2, 3, 4, 5, 6, 7, 8]
RLF_SINR_THRESHOLD = -5.0
PRB_TOTAL = 139.0
POWER = {"p0_w": 130.0, "p_max_w": 20.0, "delta_p": 4.7, "p_sleep_w": 75.0}
STEPS = [10, 20, 30, 40, 50, 60, 70, 80, 90, 98]  # 10 evenly spaced indications


def p95(values):
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    k = 0.95 * (len(s) - 1)
    f = math.floor(k)
    c = min(f + 1, len(s) - 1)
    return float(s[f] + (s[c] - s[f]) * (k - f))


def load_table_rows(cur, timestamp, table, columns):
    cols = ", ".join(columns)
    return cur.execute(
        f"SELECT {cols} FROM {table} WHERE timestamp = ?", (timestamp,)
    ).fetchall()


def num(x):
    return 0.0 if x is None else float(x)


def cell_kpis(cur, timestamp, with_sinr=True):
    """Mirror read_kpms(UE_KPMS) + cell_kpis_from_dataframe for one timestamp."""
    du_cols = ["ueImsiComplete", "nrCellId", "qosflowpdcppduvolumedl_filter",
               "tbtotnbrdl1", "rruprbuseddl", "tbtotnbrdlinitial64qam",
               "tbtotnbrdlinitialqpsk", "tbtotnbrdlinitial16qam",
               "qosflowpdcppduvolumedl_filterueid", "tbtotnbrdl1ueid",
               "rruprbuseddlueid", "tbtotnbrdlinitial64qamueid",
               "tbtotnbrdlinitialqpskueid", "tbtotnbrdlinitial16qamueid"]
    rows = load_table_rows(cur, timestamp, "du", du_cols)
    if with_sinr:
        # INNER JOIN gnb_cu_cp ON (timestamp, ueImsiComplete), like read_kpms
        sinr_rows = dict()
        for ue, sinr in cur.execute(
            "SELECT ueImsiComplete, l3_serving_sinr FROM gnb_cu_cp WHERE timestamp = ?",
            (timestamp,),
        ).fetchall():
            sinr_rows[ue] = num(sinr)
        # INNER JOIN semantics: UEs absent from gnb_cu_cp are dropped
        joined = [row + (sinr_rows[row[0]],) for row in rows if row[0] in sinr_rows]
    else:
        joined = [row + (float("nan"),) for row in rows]
    return joined


def aggregate(joined, cell_states):
    # group per cell
    per_cell = {c: [] for c in CELL_IDS}
    for row in joined:
        ue, cell = row[0], int(row[1])
        if cell in per_cell:
            per_cell[cell].append(row)

    out = {}
    for cell in CELL_IDS:
        rows = per_cell[cell]

        def counter(idx, ueid_idx):
            # "max" aggregation; if total is 0, sum the ".UEID" column
            # (grouped_with_ue_fallback in es_env.py)
            vals = [num(r[idx]) for r in rows]
            if not vals:
                return 0.0
            total = max(vals)
            if total == 0.0 and ueid_idx is not None:
                return sum(num(r[ueid_idx]) for r in rows)
            return total

        # columns: 0 ue, 1 cell, 2 qosflowvol, 3 tbtot, 4 prb, 5 tb64, 6 qpsk, 7 tb16,
        #          8 sinr, 9 qosvol_ueid, 10 tbtot_ueid, 11 prb_ueid, 12 tb64_ueid,
        #          13 qpsk_ueid, 14 tb16_ueid
        throughput = counter(2, 9)
        tb = counter(3, 10)
        prb = counter(4, 11)
        tb64 = counter(5, 12)
        tbqpsk = counter(6, 13)
        tb16 = counter(7, 14)

        # RLF per unique UE (min SINR per UE, then count < threshold)
        ue_sinr = {}
        for r in rows:
            ue = r[0]
            sinr = r[8]
            if not math.isnan(sinr):
                ue_sinr[ue] = min(ue_sinr.get(ue, float("inf")), sinr)
        rlf = sum(1 for s in ue_sinr.values() if s < RLF_SINR_THRESHOLD)
        total_ues = len(ue_sinr) if ue_sinr else 0

        on = int(cell_states.get(cell, 1))
        load = max(0.0, min(1.0, prb / PRB_TOTAL))
        p_on = POWER["p0_w"] + POWER["delta_p"] * POWER["p_max_w"] * load
        power = p_on if on else POWER["p_sleep_w"]
        mod_total = tbqpsk + tb16 + tb64
        tb64r = tb64 / mod_total if mod_total > 0 else 0.0
        rlf_pct = (rlf / total_ues * 100.0) if total_ues > 0 else 0.0
        out[cell] = {
            "thr": throughput, "tb": tb, "prb": prb, "tb64": tb64,
            "rlf": rlf, "ues": total_ues, "power": power,
            "ee": throughput / max(power, 1e-9), "prb_pct": prb / PRB_TOTAL * 100.0,
            "tb64r": tb64r, "rlf_pct": rlf_pct, "on": on,
        }
    return out


def main():
    con = sqlite3.connect(DB)
    cur = con.cursor()
    grafana = {ts: (thr, en, rlf) for ts, thr, en, rlf in cur.execute(
        "SELECT timestamp, throughput, en_cons, rlf FROM grafana").fetchall()}
    steps_ts = cur.execute(
        "SELECT timestamp, step FROM grafana ORDER BY step"
    ).fetchall()
    ts_by_step = {step: ts for ts, step in steps_ts}

    # window mean of the last 4 global throughputs (grafana, bytes/indication)
    thr_series = [t for _, t, _ in sorted(grafana.items())] if False else None
    steps_sorted = [s for _, s in steps_ts]
    thr_by_step = {step: grafana[ts][0] for ts, step in steps_ts if ts in grafana}

    states = []
    for step in STEPS:
        ts = ts_by_step[step]
        bs_rows = cur.execute(
            "SELECT cellid, state FROM bsState WHERE timestamp <= ? ORDER BY timestamp DESC",
            (ts,),
        ).fetchall()
        # cell state at ts: latest bsState entry at or before ts per cell
        cell_states, seen = {}, set()
        for cellid, state in bs_rows:
            if cellid in seen:
                continue
            seen.add(cellid)
            cell_states[cellid] = int(state)

        joined = cell_kpis(cur, ts, with_sinr=True)
        if not joined:  # fallback: DU-only (no SINR rows)
            joined = cell_kpis(cur, ts - 100, with_sinr=True)
        kpis = aggregate(joined, cell_states)

        # PDCP latency per indication from lte_cu_up (LTE anchor, all UEs).
        # NOTE: this run's gnb_cu_up predates the NR latency columns, so the
        # anchor latency is the only real latency in the DB (see report).
        lat_rows = cur.execute(
            "SELECT drbpdcpsdudelaydlcellaveragelatency FROM lte_cu_up "
            "WHERE timestamp = ? AND drbpdcpsdudelaydlcellaveragelatency IS NOT NULL",
            (ts,),
        ).fetchall()
        all_lat = [float(r[0]) for r in lat_rows]

        cell_list = []
        for cell in CELL_IDS:
            k = kpis[cell]
            cell_list.append({
                "id": cell, "on": k["on"], "ues": k["ues"],
                "thr_bytes": round(k["thr"], 1),
                "power_w": round(k["power"], 1),
                "ee": round(k["ee"], 1),
                "rlf": int(k["rlf"]), "rlf_pct": round(k["rlf_pct"], 1),
                "prb": round(k["prb"], 1), "prb_pct": round(k["prb_pct"], 1),
                "tb64": round(k["tb64"], 1), "tb64_ratio": round(k["tb64r"], 3),
            })
        thr_global = sum(k["thr"] for k in kpis.values())
        window = [thr_by_step.get(step - i) for i in range(4)]
        window = [w for w in window if w is not None]
        g = grafana.get(ts, (None, None, None))
        states.append({
            "step": step,
            "state": {
                "t_ms": ts,
                "cells": cell_list,
                "bs_on": sum(k["on"] for k in kpis.values()),
                "thr_bytes_ind": round(thr_global, 1),
                "thr_window4_bytes": round(sum(window) / len(window), 1) if window else round(thr_global, 1),
                "lat_mean_ms": round(sum(all_lat) / len(all_lat), 2) if all_lat else 0.0,
                "lat_p95_ms": round(p95(all_lat), 2) if all_lat else 0.0,
                "rlf_max": int(max(k["rlf"] for k in kpis.values())),
            },
            "check_grafana_thr": g[0],
            "check_grafana_en_cons": g[1],
        })

    OUT.write_text(json.dumps({"source": str(DB), "steps": STEPS, "states": states}, indent=1))
    print(f"wrote {OUT} ({len(states)} states)")
    for s in states:
        st = s["state"]
        print(f"step {s['step']:>3}: thr={st['thr_bytes_ind']:>9.1f} (grafana {s['check_grafana_thr']}) "
              f"bs_on={st['bs_on']} rlf_max={st['rlf_max']} lat_p95={st['lat_p95_ms']}ms")


if __name__ == "__main__":
    main()
