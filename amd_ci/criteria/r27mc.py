#!/usr/bin/env python3
"""Criteria for probes/r27mc_probe.py: the patched decode ran with INT8 attention on the card, against the old way in the same process."""
TITLE = "MiniMax-H3 video decode, patched tree, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    h = obs.get("head") or {}; f = h.get("full") or {}
    return [("whole decodes measured", bool(h.get("done")), str(h.get("errors"))[:500]), ("the new parts ran", all(q.get("int8 attention calls") for q in f.get("space patch") or [{}]), str(h.get("levers"))[:300]), ("the kernel test passed on the card", " passed" in str(h.get("tests")) and "failed" not in str(h.get("tests")) and "skipped" not in str(h.get("tests")), str(h.get("tests"))[-300:])]
def head_is_worse(base, head):
    f = head.get("full") or {}; m, p = (min(q["s"] for q in f[k]) for k in ("space main", "space patch")); return p > m, f"main {m} s, patch {p} s"
def table(obs):
    h = obs.get("head") or {}; return "\n".join(["| | |", "|---|---|"] + [f"| {k} | {h.get(k)} |" for k in ("versions", "padded", "levers", "chunk", "full", "same", "space", "bunny", "errors")])
