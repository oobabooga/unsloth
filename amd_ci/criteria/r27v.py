#!/usr/bin/env python3
"""Criteria for probes/r27v_probe.py: every arm decoded a whole clip and the new paths ran."""
TITLE = "MiniMax-H3 video decode under Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    h = obs.get("head") or {}; f = h.get("full") or {}
    return [("whole decodes measured", bool(h.get("done")), str(h.get("errors"))[:500]), ("weights were padded", (h.get("padded layers") or 0) > 200, str(h.get("padded layers"))), ("INT8 blocks ran", bool(h.get("rdna")) and all((f.get("space " + n) or [{}])[0].get("int8 stacks") for n in ("int8 one", "int8 two", "int8 four")), str(h.get("rdna")))]
def head_is_worse(base, head): return not head.get("done"), "measured"
def table(obs):
    h = obs.get("head") or {}; return "\n".join(["| | |", "|---|---|"] + [f"| {k} | {h.get(k)} |" for k in ("versions", "place", "padded layers", "chunk", "full", "best", "int8 build s", "errors")])
