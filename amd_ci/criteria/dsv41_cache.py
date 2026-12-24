#!/usr/bin/env python3
"""DeepSeek-V4.1 generate: the base recomputes the whole text for every token, the head reads one token per step and gives the same float32 tokens."""
TITLE = "DeepSeek-V4.1 generates with a KV cache, gfx1151, base vs head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "nvidia", "windows"]
FP32 = ("tiny_mxfp4_fp32", "tiny_bf16_fp32")
GEN = FP32 + ("cold_uncached", "cold_cached", "cold_cached_compiled", "warm", "warm_compiled")
def _a(o, n): return ((o or {}).get("arms") or {}).get(n) or {}
def _full(new): return sum(range(64, 64 + new))
def _grpo(x): return {k: (v.get("out") if isinstance(v.get("out"), dict) else {}) for k, v in (x.get("cells") or {}).items()}
MODE = "regression"
def gates(obs): return [(f"head {n}: finished on the GPU", _a(obs.get("head"), n).get("rc") == 0 and _a(obs.get("head"), n).get("gpu") not in (None, "cpu"), str(_a(obs.get("head"), n).get("tail"))[-300:]) for n in GEN]
def head_is_worse(base, head):
    bad = [f"{n} batch {b}" for n in FP32 for b in (1, 4) if (_a(head, n).get(f"same_bs{b}") or {}).get("rows_equal") != b]
    return bool(bad), str(bad)
def table(obs):
    rows = ["| arm | batch | new | rep | cache | s | new graphs |", "|---|---|---|---|---|---|---|"]
    for n in GEN:
        for g in _a(obs.get("head"), n).get("gen") or []: rows.append(f"| {n} | {g['bs']} | {g['new']} | {g['rep']} | {g['cache']} | {g['s']} | {g['new_graphs']} |")
    return "\n".join(rows)
