#!/usr/bin/env python3
"""Criteria for probes/r37p_probe.py: 30 unloads right behind a load; base keeps the card reserved at least once, head never."""
TITLE = "Unload right after a load, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _s(o): return (o or {}).get("summary") or {}
def gates(obs):
    b, h = _s(obs.get("base")), _s(obs.get("head"))
    return [("30 loads on both", b.get("loads") == 30 and h.get("loads") == 30, f"{b} {h}"),
            ("base shows the defect", (b.get("kept_over_1_gib") or 0) > 0, str(b))]
def head_is_worse(base, head):
    h = _s(head)
    slow = (h.get("unload_median_s") or 99) > (_s(base).get("unload_median_s") or 0) + 0.1
    return h.get("kept_over_1_gib") != 0 or slow, f"base {_s(base)}, head {h}"
def table(obs):
    k = ("loads", "kept_over_1_gib", "most_mib", "unload_median_s")
    return "\n".join(["| state | " + " | ".join(k) + " |", "|---" * (len(k) + 1) + "|"] + [f"| {s} | " + " | ".join(str(_s(obs.get(s)).get(n)) for n in k) + " |" for s in ("base", "head")])
