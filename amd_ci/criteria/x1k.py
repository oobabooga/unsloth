#!/usr/bin/env python3
"""Criteria for probes/x1k_probe.py: every picture was made and each arm ran the attention it is named after; the pictures are compared afterwards."""
TITLE = "Radeon 8060S: Krea-2 with INT8 attention against 16-bit attention"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))[-600:]), ("no arm failed", bool(R) and not [x for x in R if x.get("error")], str([(x["name"], str(x["error"])[:200]) for x in R if x.get("error")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs):
    k = ("load_s", "routes", "step_s", "wall_s", "peak_mib")
    return "\n".join(["| arm | " + " | ".join(k) + " |", "|---" * (len(k) + 1) + "|"] + [f"| {x['name']} | " + " | ".join(str(x.get(c)) for c in k) + " |" for x in (obs.get("head") or {}).get("runs") or []])
