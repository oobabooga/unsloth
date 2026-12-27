#!/usr/bin/env python3
"""Criteria for probes/r31z_probe.py: every arm ran; the clips are judged by eye and by numbers afterwards."""
TITLE = "Radeon 8060S: Wan 2.2 5B, 49 frames at few steps"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("no arm failed", bool(R) and not [x for x in R if x.get("error")], str([(x["arm"], x["error"][:200]) for x in R if x.get("error")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
