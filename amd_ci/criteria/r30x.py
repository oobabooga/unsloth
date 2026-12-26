#!/usr/bin/env python3
"""Criteria for probes/r30x_probe.py. The look is judged from the pictures."""
TITLE = "Radeon 8060S: an INT8 file picked from a folder draws the same pixels as the same model picked on the Hub"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; c = h.get("cells") or {}
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
            ("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))),
            ("every cell did what it should", bool(c) and all(v.get("ok") for v in c.values()), str({k: (v.get("why") or v.get("error")) for k, v in c.items() if not v.get("ok")})[:900])]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
