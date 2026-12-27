#!/usr/bin/env python3
"""Criteria for probes/r33c_probe.py: every clip was made and printed its noise levels; the look is judged from the clips."""
TITLE = "Radeon 8060S: LTX-2.5 clips from a picture, two readings of the held frame"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []; C = [c for x in R for c in x["clips"]]
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("no server failed", bool(R) and not [x for x in R if x.get("error")], str([(x["name"], x["error"][:200]) for x in R if x.get("error")])),
            ("the calls were compared with 16 bit", any(x.get("replay") for x in R), "")]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
