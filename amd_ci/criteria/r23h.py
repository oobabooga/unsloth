#!/usr/bin/env python3
"""Criteria for probes/r23h_probe.py: a measurement, no verdict."""
TITLE = "Radeon 8060S: start checks after an update, H3 clips and pictures"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}
    return [("trees differ", h.get("trees") == {"base": [False, False], "head": [True, True]}, str(h.get("trees")))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
