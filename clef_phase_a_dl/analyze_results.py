#!/usr/bin/env python
"""Aggregate the clef-flash Phase A probe results.

Per arm (nosla/sla): argmax actions of the 10 states (bitstring + action index
+ ON/OFF cell lists), mean/p95 latency, peak anon RSS, and probability stats
(top prob, entropy) to gauge zero-shot decisiveness.
"""
import json
import math
import statistics

results = json.load(open("/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/results.json"))


def bits_to_cells(bits: str):
    # MSB-first display: leftmost = cell 8, rightmost (LSB) = cell 2
    on = [2 + i for i in range(7) if bits[6 - i] == "1"]
    off = [2 + i for i in range(7) if bits[6 - i] == "0"]
    return on, off


def action_index(bits: str) -> int:
    # LSB = cell 2 = last displayed char
    return int(bits[::-1], 2)


arms = {"nosla": [], "sla": []}
for rec in results:
    arm = rec["request"].rsplit("_", 1)[-1]
    arms[arm].append(rec)

summary = {}
for arm, recs in arms.items():
    lats = [r["wall_s"] for r in recs if r["error"] is None]
    actions = []
    for r in recs:
        a = (r.get("answers") or {}).get("action") or {}
        probs = a.get("probabilities") or {}
        choice = a.get("choice")
        if choice is None or not probs:
            actions.append({"state": r["request"], "error": r.get("error")})
            continue
        on, off = bits_to_cells(choice)
        top = max(probs.items(), key=lambda kv: kv[1])
        ent = -sum(p * math.log2(p) for p in probs.values() if p > 0)
        actions.append({
            "state": r["request"].replace(f"_{arm}", ""),
            "bits": choice,
            "action_idx": action_index(choice),
            "on_cells": on,
            "off_cells": off,
            "confidence": a.get("confidence"),
            "top_prob": round(top[1], 4),
            "entropy_bits": round(ent, 2),
        })
    summary[arm] = {
        "n_ok": len(lats),
        "latency_mean_s": round(statistics.mean(lats), 1) if lats else None,
        "latency_p95_s": round(sorted(lats)[int(math.ceil(0.95 * len(lats))) - 1], 1) if lats else None,
        "latency_min_s": round(min(lats), 1) if lats else None,
        "latency_max_s": round(max(lats), 1) if lats else None,
        "peak_anon_mb": max((r["peak_anon_mb"] for r in recs), default=None),
        "actions": actions,
    }

out_path = "/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/summary.json"
json.dump(summary, open(out_path, "w"), indent=1)
for arm, s in summary.items():
    print(f"=== {arm} ===  n_ok={s['n_ok']}  lat mean={s['latency_mean_s']}s "
          f"p95={s['latency_p95_s']}s (min {s['latency_min_s']} max {s['latency_max_s']})  "
          f"anon_peak={s['peak_anon_mb']}MB")
    for a in s["actions"]:
        print(f"  {a['state']:14s} bits={a.get('bits')}  idx={a.get('action_idx'):3d}  "
              f"ON={a.get('on_cells')} OFF={a.get('off_cells')}  conf={a.get('confidence')} "
              f"top={a.get('top_prob')} H={a.get('entropy_bits')}")
print("\nwrote", out_path)
