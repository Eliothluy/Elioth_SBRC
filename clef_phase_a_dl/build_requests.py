#!/usr/bin/env python
"""Build /v1/systemone request bodies for the 10 real states, 2 arms (nosla/sla).

Choice question with 128 options: 7-bit bitstrings, MSB-first display
(leftmost = cell 8, rightmost/LSB = cell 2), '1' = ON, '0' = sleep.
Also estimates the prompt size with the real clef tokenizer (no model load).
"""
import json
import sys

STATES = json.load(open("/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/states.json"))
OUTDIR = "/mnt/legitbet/elioth_sbrc/clef_phase_a_dl/requests"

SLA_SENTENCE = ("the network must keep window throughput >= 53680 bytes per "
                "indication; do not sleep cells if that would violate it")

BASE_INSTR = (
    "You are the energy-saving xApp of an NSA Open RAN network: one LTE anchor "
    "eNB (cell 1) plus 7 NR gNB cells (2..8). The state is the last 100 ms "
    "indication of KPMs. Choose the ON/OFF action to apply to the 7 NR cells "
    "for the next window. Each option is a 7-bit string, leftmost bit = cell 8, "
    "rightmost bit (LSB) = cell 2; '1' = keep the cell ON, '0' = sleep its RF "
    "front-end. Sleeping cells saves energy but removes their capacity and UEs "
    "fall back to the LTE anchor. Balance energy saving against throughput and "
    "radio-link failures (rlf)."
)


def option_text(a: int) -> str:
    bits = format(a, "07b")  # MSB first = cell 8 ... LSB = cell 2
    on = [2 + i for i in range(7) if (a >> i) & 1]
    off = [2 + i for i in range(7) if not (a >> i) & 1]
    if len(on) == 7:
        d = "keep all 7 NR cells ON"
    elif not on:
        d = "sleep all 7 NR cells"
    else:
        d = "ON " + ",".join(map(str, on)) + " | sleep " + ",".join(map(str, off))
    return bits, d


def build_request(state_obj, arm: str) -> dict:
    instructions = BASE_INSTR
    if arm == "sla":
        instructions += "\nHARD SERVICE CONSTRAINT: " + SLA_SENTENCE
    criteria = {}
    for a in range(128):
        bits, d = option_text(a)
        criteria[bits] = d
    return {
        "model": "clef-flash",
        "state": state_obj,
        "questions": {
            "action": {
                "type": "choice",
                "instructions": instructions,
                "criteria": criteria,
            }
        },
    }


import os
os.makedirs(OUTDIR, exist_ok=True)
n = 0
for s in STATES:
    for arm in ("nosla", "sla"):
        path = f"{OUTDIR}/{s['id']}_{arm}.json"
        with open(path, "w") as f:
            json.dump(build_request(s["state"], arm), f, ensure_ascii=False)
        n += 1
print(f"wrote {n} request bodies to {OUTDIR}")

# --- prompt size estimate with the real tokenizer (tokenizer only, no weights)
try:
    from transformers import AutoTokenizer
    snap = ("/home/eliothluy/.cache/huggingface/hub/models--Cloudflare--clef-flash/"
            "snapshots/22b75507981345858dd152fbd9a6f8c0c4068b0a")
    tok = AutoTokenizer.from_pretrained(snap)
    rec0 = json.load(open(f"{OUTDIR}/{STATES[0]['id']}_sla.json"))
    # replica of joint_schema_model.encode_record sizes (text-only)
    sys_p = ("Read the complete state and schema. Decide every field jointly. "
             "Each answer must be exactly one of that field's allowed options.")
    prefix = f"<|im_start|>system\n{sys_p}<|im_end|>\n<|im_start|>user\nSTATE:\n"
    suffix = "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"
    for arm in ("nosla", "sla"):
        req = json.load(open(f"{OUTDIR}/{STATES[0]['id']}_{arm}.json"))
        state_txt = json.dumps(req["state"], ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        schema = "\n\nSCHEMA FIELDS:\n\nFIELD 1\nID: action\nTYPE: choice\nINSTRUCTION: " \
                 + req["questions"]["action"]["instructions"] + "\nALLOWED OPTIONS:\n"
        for k, v in req["questions"]["action"]["criteria"].items():
            schema += f'OPTION ?: {{"option_id":"{k}","description":"{v}"}}\n'
        schema += "END FIELD\n"
        n_pre = len(tok(prefix, add_special_tokens=False).input_ids)
        n_state = len(tok(state_txt, add_special_tokens=False).input_ids)
        n_schema = len(tok(schema, add_special_tokens=False).input_ids)
        n_suf = len(tok(suffix, add_special_tokens=False).input_ids)
        print(f"{arm}: prefix={n_pre} state={n_state} schema={n_schema} suffix={n_suf} "
              f"TOTAL~{n_pre + n_state + n_schema + n_suf}")
except Exception as e:  # noqa
    print("tokenizer estimate skipped:", type(e).__name__, e)
