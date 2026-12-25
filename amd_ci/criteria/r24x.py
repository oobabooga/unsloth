#!/usr/bin/env python3
"""Criteria for probes/r24x_probe.py: a measurement; void when a cell did not run or a state was not reached."""
TITLE = "Radeon 8060S on Windows: pictures after a load with a full and with an empty file cache"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("every cell ran", not h.get("void") and not h.get("error") and bool(h.get("runs")), str(h.get("void") or h.get("error")))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
