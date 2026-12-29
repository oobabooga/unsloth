#!/usr/bin/env python3
"""Criteria for probes/r38h_probe.py: after Speed compiled the model, main refuses the LoRA; the branch draws it, and the pictures without it are the compiled ones again."""
TITLE = "A LoRA after Speed compiled the model, gfx1151"
MODE = "regression"
NEEDS = []
C = ("klein", "sdxl")
def _p(o): return (o or {}).get("pictures") or {}
def _s(p, k): return (p.get(k) or {}).get("sha")
def _was(p): return [c for c in C if (p.get(f"{c}_none_6") or {}).get("compiled")]
def gates(obs):
    b, h = _p(obs.get("base")), _p(obs.get("head"))
    return [("no error", not any((obs.get(x) or {}).get("error") for x in ("base", "head")), str([(obs.get(x) or {}).get("error") for x in ("base", "head")])[-600:]),
            ("a model was compiled on both", bool(_was(b)) and _was(b) == _was(h), f"{_was(b)} {_was(h)}"),
            ("main refuses the LoRA there", all((b.get(f"{c}_lora_1") or {}).get("refused") for c in _was(b)), str([(b.get(f"{c}_lora_1") or {}).get("refused") for c in C])[:500]),
            ("both draw the same with a LoRA from a fresh load", all(_s(b, f"{c}_fresh_lora_1") == _s(h, f"{c}_fresh_lora_1") is not None for c in C), "")]
def head_is_worse(base, head):
    h = _p(head); bad = []
    for c in _was(h):
        if not _s(h, f"{c}_lora_1") or _s(h, f"{c}_lora_1") not in (_s(h, f"{c}_fresh_lora_1"), _s(h, f"{c}_eager_lora_1")): bad.append(f"{c}: the LoRA picture is neither the fresh load's nor the Eager load's")
        if not (h.get(f"{c}_none_10") or {}).get("compiled"): bad.append(f"{c}: not compiled again")
    return bool(bad), "; ".join(bad) or "the LoRA picture is that of a load that never compiled, and the model compiles again without it"
def table(obs):
    k = ("s", "sha", "compiled", "bg", "active", "graphs", "supports_lora", "vs", "refused")
    rows = ["| state | load | " + " | ".join(("s", "family", "quant", "dtype", "offload", "speed")) + " |", "|---" * 8 + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c)) for c in ("s", "family", "quant", "dtype", "offload", "speed")) + " |" for s in ("base", "head") for n, x in ((obs.get(s) or {}).get("loads") or {}).items()]
    return "\n".join(rows + ["", "| state | picture | " + " | ".join(k) + " |", "|---" * (len(k) + 2) + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c))[:400].replace("|", "/").replace("\n", " ") for c in k) + " |" for s in ("base", "head") for n, x in _p(obs.get(s)).items()])
