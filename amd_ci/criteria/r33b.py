#!/usr/bin/env python3
"""Criteria for probes/r33b_probe.py: every clip was made and printed its noise levels; the look is judged from the clips."""
TITLE = "Radeon 8060S: full LTX models, two noise schedules"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []; C = [c for x in R for c in x["clips"]]
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("no server failed", bool(R) and not [x for x in R if x.get("error")], str([(x["name"], x["error"][:200]) for x in R if x.get("error")])),
            ("every clip was made", len(C) == len((h.get("plan") or "").split(",")) and all(c.get("file") for c in C), str(len(C))), ("every clip printed its levels", bool(C) and all(c.get("levels") for c in C), "")]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
