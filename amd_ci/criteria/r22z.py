#!/usr/bin/env python3
"""Criteria for probes/r22z_probe.py: a measurement, no verdict."""
TITLE = "Adapter sum on INT8 image layers, gfx1151"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}
    return [("kernels timed", h.get("micro_block") == 0, str(h.get("micro_block")))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
