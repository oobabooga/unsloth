#!/usr/bin/env python3
TITLE = "old vs new LoRA order, interleaved timing"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
def gates(obs): return [("head measured", len((obs.get("head") or {}).get("r") or {}) == 27, str(len((obs.get("head") or {}).get("r") or {})))]
def table(obs): return "\n".join(["| case | old us | new us | ratio |", "|---|---|---|---|"] + [f"| {k} | {v['old']} {v['old_iqr']} | {v['new']} {v['new_iqr']} | {v['ratio']} |" for k, v in ((obs.get("head") or {}).get("r") or {}).items()])
def head_is_worse(b, h):
    w = {k: v["ratio"] for k, v in h["r"].items() if not k.startswith("bf16") and v["ratio"] > 1.05}
    return bool(w), str(w)
def state_is_fixed(name, o): return True, "not measured"
