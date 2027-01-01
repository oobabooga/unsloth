#!/usr/bin/env python3
"""Criteria for probes/r48z_probe.py: all starts ran; the picks are read from the log."""
TITLE = "Packed INT8 layers: the same kernel at every start"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; L = h.get("lines") or []
    return [("the script ended by itself", h.get("rc") == 0, str(L[-3:])[:600]), ("all starts ran", bool(L) and L[-1].startswith("DONE") and not any(x.startswith(("STOPPED", "GUARD")) for x in L), str(L[-1:])[:300])]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the log"
