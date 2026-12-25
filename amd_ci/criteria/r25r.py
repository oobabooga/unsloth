#!/usr/bin/env python3
"""Criteria for probes/r25r_probe.py."""
TITLE = "MiniMax-H3 video on gfx1151, INT8 attention on, with a LoRA: Q, K and V share one rounding in compiled blocks"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def gates(obs):
    h = obs.get("head") or {}; v = h.get("verdict") or {}
    return [("trees", h.get("trees") == {"P": True, "B": False}, str(h.get("trees"))), ("servers ran", bool(v) and not h.get("error"), str(h.get("error"))[:600]), ("bars", h.get("PASS") is True, str(v)[:600])]


def head_is_worse(base, head): return False, "see the bars"


def table(obs):
    h = obs.get("head") or {}
    return "\n".join([str({k: h.get(k) for k in ("verdict", "step", "peak", "distance", "engaged")}), "", "| clip | s | later step s | peak MiB | frames |", "|---|---|---|---|---|"] + [f"| {n} | {c.get('s')} | {c.get('later_step_s')} | {c.get('peak_mib')} | {c.get('frames')} |" for n, c in (h.get("clips") or {}).items()])
