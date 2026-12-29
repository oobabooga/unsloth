#!/usr/bin/env python3
"""Criteria for probes/r37e_probe.py: a FLUX.3 LoRA with one qkv layer draws the picture of the same LoRA in separate layers."""
TITLE = "FLUX.3 LoRA with one qkv layer in the Vulkan engine, gfx1151"
MODE = "regression"
NEEDS = []
P = ("none", "separate", "separate_again", "as_studio", "as_studio_0")
def _p(o): return (o or {}).get("pictures") or {}
def gates(obs):
    b, h = _p(obs.get("base")), _p(obs.get("head"))
    return [("all pictures on both", all(k in x and x[k].get("sha") for x in (b, h) for k in P), str((obs.get("base") or {}).get("error"))[-300:] + str((obs.get("head") or {}).get("error"))[-300:]),
            ("the engine repeats its picture", all(x["separate"]["sha"] == x["separate_again"]["sha"] for x in (b, h) if len(x) == 5), ""),
            ("the LoRA changes the picture", all(x["none"]["sha"] != x["separate"]["sha"] for x in (b, h) if len(x) == 5), ""),
            ("base shows the defect", bool(b) and b.get("as_studio", {}).get("sha") != b.get("separate", {}).get("sha"), str(b.get("as_studio")))]
def head_is_worse(base, head):
    h = _p(head); ok = h.get("as_studio", {}).get("sha") == h.get("separate", {}).get("sha") and h.get("as_studio_0", {}).get("sha") == h.get("none", {}).get("sha")
    return not ok, "head draws the picture of the separate layers" if ok else str(h)[:900]
def table(obs):
    k = ("copy", "sha", "vs_separate", "s", "log")
    return "\n".join(["| state | picture | " + " | ".join(k) + " |", "|---" * (len(k) + 2) + "|"] + [f"| {s} | {n} | " + " | ".join(str(x.get(c))[:200].replace("|", "/") for c in k) + " |" for s in ("base", "head") for n, x in _p(obs.get(s)).items()])
