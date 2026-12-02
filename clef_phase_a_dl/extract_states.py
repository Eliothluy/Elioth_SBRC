#!/usr/bin/env python
"""Extract 10 real states from the always_on_seed555 ns-3 run database.

Builds compact JSON states (per-cell KPIs mirroring es_env.py's 12 features,
plus the LTE PDCP latency where present) for the clef-flash Phase A probe.
Writes states.json + the two systemone request bodies per state are built by
build_requests.py. No synthetic data: everything comes from database.db.
"""
import json
import sqlite3
import sys

DB = sys.argv[1] if len(sys.argv) > 1 else (
    "/mnt/legitbet/elioth_sbrc/ns-o-ran-gym/examples/output/real_runs/"
    "always_on_seed555/eb9662d9-f7f3-48d0-8fd2-17a3cecf1f84/database.db"
)
OUT = sys.argv[2] if len(sys.argv) > 2 else "/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/states.json"

NR_CELLS = (2, 3, 4, 5, 6, 7, 8)
RLF_SINR = -5.0
N_STATES = 10


def fnum(x):
    """Coerce datalake values to float, None if empty."""
    if x is None or x == "":
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def r2(x, nd=2):
    return None if x is None else round(x, nd)


con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
cur = con.cursor()

ts_list = [r[0] for r in cur.execute(
    "SELECT DISTINCT timestamp FROM du ORDER BY timestamp")]
# 10 states evenly spread over the episode (skip the very first indications
# where UEs are still attaching: start at index 10).
idx = [10 + round(i * (len(ts_list) - 11) / (N_STATES - 1)) for i in range(N_STATES)]
states = []
for k, ti in enumerate(idx):
    ts = ts_list[ti]

    # --- global bs_on: latest bsState row at or before ts (bsState ts offset -100 ms)
    bs_ts = cur.execute(
        "SELECT MAX(timestamp) FROM bsState WHERE timestamp <= ?", (ts,)
    ).fetchone()[0]
    bs_on = cur.execute(
        "SELECT COUNT(*) FROM bsState WHERE timestamp = ? AND state = 1", (bs_ts,)
    ).fetchone()[0]

    cells = {}
    # --- NR cells 2..8: du (L2) + gnb_cu_cp (SINR/RLF)
    # ns-O-RAN DU counters are cell-wide values repeated on every UE row, so
    # the env aggregates with max (es_env.cell_kpis_from_dataframe,
    # aggregation="max") and falls back to the per-UE .UEID column when the
    # cell-wide counter is 0. Mirror that here.
    for cell in NR_CELLS:
        du_rows = cur.execute(
            "SELECT qosflowpdcppduvolumedl_filter, qosflowpdcppduvolumedl_filterueid,"
            " tbtotnbrdl1, tbtotnbrdlinitialqpsk,"
            " tbtotnbrdlinitial16qam, tbtotnbrdlinitial64qam, tberrtotalnbrdl1,"
            " rruprbuseddl, drbmeanactiveuedl FROM du"
            " WHERE timestamp = ? AND nrcellid = ?", (ts, cell)
        ).fetchall()

        def cellwide(main_i, ueid_i):
            vals = [fnum(r[main_i]) for r in du_rows if fnum(r[main_i]) is not None]
            m = max(vals, default=0.0)
            if m > 0.0:
                return m
            ue_vals = [fnum(r[ueid_i]) for r in du_rows if fnum(r[ueid_i]) is not None]
            return sum(ue_vals)

        thr = cellwide(0, 1)
        tb = cellwide(2, 2)
        qpsk = cellwide(3, 3)
        q16 = cellwide(4, 4)
        q64 = cellwide(5, 5)
        tberr = cellwide(6, 6)
        prb = cellwide(7, 7)
        prb_pct = prb / 139.0 * 100.0
        ues = max([fnum(r[8]) or 0.0 for r in du_rows], default=0.0)

        sinr_rows = cur.execute(
            "SELECT ueimsicomplete, l3_serving_sinr FROM gnb_cu_cp"
            " WHERE timestamp = ? AND cellid = ?", (ts, cell)
        ).fetchall()
        per_ue = {}
        for ue, s in sinr_rows:
            sf = fnum(s)
            if sf is not None and (ue not in per_ue or sf < per_ue[ue]):
                per_ue[ue] = sf
        rlf = sum(1 for s in per_ue.values() if s < RLF_SINR)
        sinr_mean = sum(per_ue.values()) / len(per_ue) if per_ue else None

        # NOTE: this fork's gnb_cu_up datalake table has no PDCP latency column
        # (only lte_cu_up carries drbpdcpsdudelaydlcellaveragelatency, below).
        entry = {
            "thr_bytes": round(thr),
            "prb_pct": r2(prb_pct, 1),
            "sinr_db": r2(sinr_mean, 1),
            "rlf": rlf,
            "tb": round(tb),
            "tb64qam": round(q64),
            "tb_err": round(tberr),
            "ues": round(ues),
        }
        cells[str(cell)] = entry

    # --- LTE anchor cell 1: lte_cu_up (bytes + PDCP latency) + lte_cu_cp (SINR)
    # m_pdcpbytesdlcelldltxvolume is cell-wide, repeated per UE row -> MAX.
    up = cur.execute(
        "SELECT MAX(m_pdcpbytesdlcelldltxvolume), MAX(drbpdcpsdudelaydlcellaveragelatency)"
        " FROM lte_cu_up WHERE timestamp = ? AND cellid = 1", (ts,)
    ).fetchone()
    sinrs1 = [fnum(r[0]) for r in cur.execute(
        "SELECT samecellsinr FROM lte_cu_cp WHERE timestamp = ? AND cellid = 1", (ts,))]
    sinrs1 = [s for s in sinrs1 if s is not None]
    cells["1_lte_anchor"] = {
        "thr_bytes": round(fnum(up[0]) or 0.0),
        "pdcp_delay_ms": r2(fnum(up[1]), 1),
        "sinr_db": r2(sum(sinrs1) / len(sinrs1), 1) if sinrs1 else None,
        "rlf": sum(1 for s in sinrs1 if s is not None and s < RLF_SINR),
    }

    states.append({
        "id": f"seed555_t{ti:02d}",
        "kpm_ts": ts,
        "sim_time_ms": round((ts - ts_list[0]) / 1e6 * 1000),
        "state": {
            "bs_on": bs_on,
            "window_ms": 100,
            "cells": cells,
            "note": "7 NR cells (2..8) + LTE anchor cell 1; values are KPM totals"
                    " in this 100 ms indication; rlf = UEs with SINR < -5 dB",
        },
    })

with open(OUT, "w") as f:
    json.dump(states, f, indent=1)

print(f"wrote {len(states)} states to {OUT}")
for s in states:
    total_thr = sum(c.get("thr_bytes", 0) for c in s["state"]["cells"].values())
    print(f"  {s['id']}  sim_ms={s['sim_time_ms']:5d}  bs_on={s['state']['bs_on']}"
          f"  total_thr={total_thr:7d}  rlf={sum(c.get('rlf', 0) for c in s['state']['cells'].values())}")
