#!/usr/bin/env python3
"""Criteria for probes/r34g_probe.py: every arm ran; the numbers are judged afterwards."""
TITLE = "Radeon 8060S: LTX-2.5 with default settings, free memory and the path of the 3D convolutions"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("no arm failed", bool(R) and not [x for x in R if x.get("error")], str([(x["name"], x["error"][:200]) for x in R if x.get("error")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
