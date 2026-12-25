#!/usr/bin/env python3
"""Criteria for probes/r23k_probe.py: a measurement, no verdict."""
TITLE = "Ryzen AI Max under Windows: image and video models, memory and load time"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees")))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
