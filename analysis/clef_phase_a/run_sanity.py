"""Phase A sanity: clef-flash (NF4 on-the-fly) on 10 real always-on states.

Memory surgery for the 6 GB GTX 1660 SUPER (sm_75):
- backbone text linears -> bitsandbytes NF4 on GPU (bnb_4bit_compute_dtype fp16;
  Turing has no bf16);
- embed_tokens -> CPU fp16, wrapped module that computes the lookup on CPU and
  moves the [1, seq, hidden] result to GPU (~25 MB per forward);
- lm_head -> CPU fp16; the joint head only indexes output-embedding ROWS of the
  option tokens (never a full-vocab matmul), so we pass a compact GPU lookup
  table (unique option-token rows + an int32 LUT of the 248320-entry vocab);
- joint schema head -> GPU fp16 (243 MB file).

ClefModel.forward is replicated 1:1 (same ops, same order) with the LUT
substituted for get_output_embeddings().weight.
"""
import json
import statistics
import sys
import time
from pathlib import Path

import torch

SNAP = Path("/home/eliothluy/.cache/huggingface/hub/models--Cloudflare--clef-flash/"
            "snapshots/22b75507981345858dd152fbd9a6f8c0c4068b0a")
STATES = Path("/mnt/legitbet/elioth_sbrc/analysis/clef_phase_a/states_alwayson_seed555.json")
OUT = Path("/mnt/legitbet/elioth_sbrc/analysis/clef_phase_a/clef_phase_a_results.json")
sys.path.insert(0, str(SNAP))

from joint_schema_model import (  # noqa: E402
    JointSchemaHead, collate_records, encode_record,
)
from test_encode import build_record  # noqa: E402

DT = torch.float16


def log(msg):
    print(msg, flush=True)


def gpu_mib():
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2**20, total / 2**20


def load_backbone():
    """Load with NF4 entirely on CPU, then move only the text decoder to GPU.

    accelerate's dispatch_model with mixed cpu/cuda device_map moved
    embed_tokens (kept out of the map by transformers' no-placement-params
    path) to the execution device and OOMed on the 6 GB card, so we bypass
    accelerate placement completely: load {"": "cpu"}, then .to(cuda) the
    text decoder subtree by hand.
    """
    from transformers import BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=DT,
        bnb_4bit_use_double_quant=True,
        llm_int8_enable_fp32_cpu_offload=True,
    )
    log("loading backbone (NF4 on CPU) ...")
    t0 = time.perf_counter()
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        SNAP,
        dtype=DT,
        quantization_config=bnb,
        device_map={"": "cpu"},
        attn_implementation="sdpa",
    )
    backbone.config.use_cache = False
    backbone.eval()
    log(f"backbone loaded on CPU in {time.perf_counter() - t0:.1f} s")

    # --- manual placement: text decoder -> GPU; embed/lm_head stay on CPU ---
    text_model = backbone.model.language_model
    embed_module = text_model.embed_tokens
    embed_weight_cpu = embed_module.weight.data.clone().cpu()
    del embed_module
    log("moving text decoder to GPU ...")
    t0 = time.perf_counter()
    text_model = text_model.to("cuda:0")
    log(f"text decoder on GPU in {time.perf_counter() - t0:.1f} s")
    wrapper = CPUOffloadEmbedding(embed_weight_cpu, torch.device("cuda:0"))
    text_model.embed_tokens = wrapper
    log(f"VRAM after text decoder move: {gpu_mib()[0]:.0f} MiB used")
    return backbone


class CPUOffloadEmbedding(torch.nn.Module):
    """Replicates nn.Embedding forward; lookup on CPU, result moved to GPU."""

    def __init__(self, weight: torch.Tensor, device: torch.device):
        super().__init__()
        self._weight = weight  # CPU fp16 [vocab, hidden]
        self._device = device

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        out = torch.nn.functional.embedding(input_ids.detach().cpu(), self._weight)
        return out.to(self._device, non_blocking=True)


class LexicalWeight:
    """Stands in for the lm_head weight matrix: rows for option tokens only."""

    def __init__(self, cpu_weight: torch.Tensor, token_ids: torch.Tensor,
                 device: torch.device):
        uniq = torch.unique(token_ids.cpu())
        self.compact = cpu_weight[uniq].to(device)  # fp16 [n_unique, hidden]
        lut = torch.full((cpu_weight.shape[0],), -1, dtype=torch.long)
        lut[uniq] = torch.arange(len(uniq))
        self.lut = lut.to(device)
        log(f"lexical LUT: {len(uniq)} unique option tokens -> compact "
            f"{tuple(self.compact.shape)} ({self.compact.numel() * 2 / 2**20:.1f} MiB)")

    def __getitem__(self, ids: torch.Tensor) -> torch.Tensor:
        return self.compact[self.lut[ids]]


def resolve_text_model(backbone):
    """Same resolution as ClefModel.forward (no media)."""
    base_model = (
        backbone.get_base_model()
        if hasattr(backbone, "get_base_model")
        else backbone
    )
    text_model = base_model.model
    if hasattr(text_model, "language_model"):
        text_model = text_model.language_model
    return base_model, text_model


def patch_embeddings(backbone):
    """Find the real embed module and replace it with the CPU-offload wrapper."""
    target = backbone.get_input_embeddings()
    for name, module in backbone.named_modules():
        for attr, child in module.named_children():
            if child is target:
                device = next(
                    p.device for p in backbone.parameters()
                    if p.device.type == "cuda"
                )
                wrapper = CPUOffloadEmbedding(
                    target.weight.data.clone().cpu().to(DT), device
                )
                setattr(module, attr, wrapper)
                log(f"embed_tokens wrapped (was at {name}.{attr})")
                return


def main():
    torch.manual_seed(0)
    device = torch.device("cuda:0")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SNAP)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    states = json.loads(STATES.read_text())["states"]

    # --- encode all records up front (also defines the lexical LUT tokens) ---
    records = {}
    encoded = {}
    for regime in ("nosla", "sla"):
        for s in states:
            key = (regime, s["step"])
            rec = build_record(s, regime)
            records[key] = rec
            encoded[key] = encode_record(tok, rec)
    all_ids = torch.tensor(
        [tid for enc in encoded.values()
         for (a, b) in enc.questions[0].option_spans
         for tid in enc.input_ids[a:b]],
        dtype=torch.long,
    )

    backbone = load_backbone()
    log(f"VRAM after backbone load: {gpu_mib()[0]:.0f} MiB used of {gpu_mib()[1]:.0f}")

    # --- joint schema head ---
    from safetensors.torch import load_file
    head_cfg = json.loads((SNAP / "joint_head_config.json").read_text())
    head = JointSchemaHead(**head_cfg)
    head.load_state_dict(load_file(SNAP / "joint_head.safetensors"), strict=True)
    head = head.to(device=device, dtype=DT).eval()
    log(f"VRAM after joint head: {gpu_mib()[0]:.0f} MiB used")

    patch_embeddings(backbone)
    base_model, text_model = resolve_text_model(backbone)
    lut = LexicalWeight(backbone.lm_head.weight.data.cpu(), all_ids, device)
    log(f"VRAM after surgery: {gpu_mib()[0]:.0f} MiB used")

    def forward_one(enc):
        batch = collate_records([enc], pad_id, device)
        with torch.inference_mode():
            outputs = text_model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
                return_dict=True,
            )
            return head(
                outputs.last_hidden_state,
                batch["input_ids"],
                batch["attention_mask"],
                batch["records"],
                lut,
            )

    # --- warm-up (first state, nosla) ---
    t0 = time.perf_counter()
    logits = forward_one(encoded[("nosla", states[0]["step"])])
    torch.cuda.synchronize()
    log(f"warm-up forward: {time.perf_counter() - t0:.1f} s; "
        f"logits: {len(logits)} question(s), {logits[0].shape} options")

    # --- measured runs ---
    results = {"meta": {
        "model": "Cloudflare/clef-flash",
        "quantization": "bnb NF4 double-quant, compute fp16 (sm_75), "
                        "embed_tokens+lm_head CPU-offloaded",
        "dtype": "float16",
        "attn_implementation": "sdpa",
    }, "runs": []}
    torch.cuda.reset_peak_memory_stats()
    timings = {"nosla": [], "sla": []}
    for regime in ("nosla", "sla"):
        for s in states:
            key = (regime, s["step"])
            enc = encoded[key]
            t0 = time.perf_counter()
            logits = forward_one(enc)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            timings[regime].append(dt)
            probs = logits[0].float().softmax(-1)[0].tolist()
            option_ids = list(enc.questions[0].option_ids)
            best = max(range(128), key=probs.__getitem__)
            top5 = sorted(range(128), key=probs.__getitem__, reverse=True)[:5]
            entry = {
                "regime": regime,
                "step": s["step"],
                "thr_bytes_ind": s["state"]["thr_bytes_ind"],
                "argmax_option": option_ids[best],
                "argmax_action_index": int(option_ids[best], 2),
                "argmax_prob": probs[best],
                "top5": [
                    {"option": option_ids[i], "p": probs[i]} for i in top5
                ],
                "p_all_on": probs[option_ids.index("1111111")],
                "p_all_off": probs[option_ids.index("0000000")],
                "latency_s": dt,
                "input_tokens": len(enc.input_ids),
            }
            results["runs"].append(entry)
            log(f"{regime:>5} step {s['step']:>3}: argmax={entry['argmax_option']} "
                f"(action {entry['argmax_action_index']:>3}, p={probs[best]:.3f}, "
                f"all_on p={entry['p_all_on']:.4f}) {dt:.2f} s")

    used, total = gpu_mib()
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20
    peak_res = torch.cuda.max_memory_reserved() / 2**20
    results["meta"]["vram"] = {
        "used_mib_after_runs": round(used),
        "total_mib": round(total),
        "peak_allocated_mib": round(peak_alloc),
        "peak_reserved_mib": round(peak_res),
    }
    for regime, ts in timings.items():
        results["meta"][f"{regime}_latency_s"] = {
            "mean": round(statistics.mean(ts), 2),
            "p95": round(statistics.quantiles(ts, n=20)[18], 2),
            "min": round(min(ts), 2),
            "max": round(max(ts), 2),
            "all": [round(t, 2) for t in ts],
        }

    OUT.write_text(json.dumps(results, indent=1))
    log(f"\nwrote {OUT}")
    log(f"VRAM: used {used:.0f}/{total:.0f} MiB; peak allocated {peak_alloc:.0f} MiB, "
        f"peak reserved {peak_res:.0f} MiB")
    for regime, ts in timings.items():
        log(f"{regime}: mean {statistics.mean(ts):.2f} s | max {max(ts):.2f} s")


if __name__ == "__main__":
    main()
