"""Phase A: encode the 128-option choice record with the tokenizer only.

Validates the schema (option spans, token budget) before any GPU load.
"""
import json
import sys
from pathlib import Path

SNAP = Path("/home/eliothluy/.cache/huggingface/hub/models--Cloudflare--clef-flash/"
            "snapshots/22b75507981345858dd152fbd9a6f8c0c4068b0a")
sys.path.insert(0, str(SNAP))
from joint_schema_model import encode_record, render  # noqa: E402

STATES = Path("/mnt/legitbet/elioth_sbrc/analysis/clef_phase_a/states_alwayson_seed555.json")

BASE_INSTR = (
    "You are the energy-saving xApp of an O-RAN base station. Choose which NR "
    "cells keep their RF front-ends awake (ON) and which go to sleep (OFF) for "
    "the next control period. The 7-bit option_id encodes the 7 controlled "
    "cells 2-8: the rightmost bit is cell 2 and the leftmost bit is cell 8; "
    "bit 1 = ON, bit 0 = OFF. State fields: per cell id/on/ues/throughput "
    "thr_bytes per 100 ms indication/power_w/ee (bytes per watt)/rlf count and "
    "rlf_pct (SINR < -5 dB)/prb and prb_pct of 139/tb64 and tb64_ratio "
    "(64-QAM transport blocks); globally bs_on (active cells), thr_bytes_ind, "
    "thr_window4_bytes (mean throughput over the last 4 indications), "
    "lat_mean_ms and lat_p95_ms (PDCP DL latency of the LTE anchor), rlf_max."
)
SLA_INSTR = BASE_INSTR + (
    " SERVICE CONSTRAINT: the network must keep window throughput >= 53680 "
    "bytes per indication; do not sleep cells if that would violate it."
)
NOSLA_INSTR = BASE_INSTR


def build_record(state_dict, regime):
    return {
        "id": f"ao555_step{state_dict['step']}",
        "state": state_dict["state"],
        "questions": {
            "action": {
                "type": "choice",
                "instructions": SLA_INSTR if regime == "sla" else NOSLA_INSTR,
                "criteria": {f"{a:07b}": None for a in range(128)},
            }
        },
    }


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    print("pad_token_id:", pad_id, "eos:", tok.eos_token_id)

    states = json.loads(STATES.read_text())["states"]
    for regime in ("nosla", "sla"):
        rec = build_record(states[0], regime)
        enc = encode_record(tok, rec)
        n_opts = len(enc.questions[0].option_spans)
        text = tok.decode(enc.input_ids)
        print(f"\n=== regime={regime} ===")
        print(f"input tokens: {len(enc.input_ids)}  questions: 1  options: {n_opts}")
        print("---- prompt head ----")
        print(text[:1200])
        print("---- schema snippet (first 2 options) ----")
        i = text.find("SCHEMA FIELDS")
        print(text[i:i + 700])
        print("---- prompt tail ----")
        print(text[-300:])

    # token stats for all 10 states
    lens = {}
    for regime in ("nosla", "sla"):
        ls = [len(encode_record(tok, build_record(s, regime)).input_ids) for s in states]
        lens[regime] = ls
        print(f"\n{regime}: tokens min={min(ls)} max={max(ls)} mean={sum(ls)/len(ls):.0f}")
    print("\nOK encode")


if __name__ == "__main__":
    main()
