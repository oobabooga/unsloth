#!/usr/bin/env python3
"""Criteria for probes/r25v_probe.py: a measurement; void when a cell did not run or a state was not reached."""
TITLE = "Radeon 8060S on Windows: MiniMax-H3 clips with a LoRA against without one"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))), ("every cell ran", not h.get("void") and not h.get("error") and bool(h.get("runs")), str(h.get("void") or h.get("error")))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return str((obs.get("head") or {}).get("verdict"))
