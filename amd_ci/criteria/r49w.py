#!/usr/bin/env python3
"""Criteria for probes/r49w_probe.py: every chat answered; the counts are read from the numbers."""
TITLE = "Chat and video model side by side: what the check counts"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("all servers ran", bool(R) and not [x for x in R if x.get("error")], str([(x["tree"], x.get("error")) for x in R if x.get("error")])),
            ("all cases", [len(x.get("cases", {})) for x in R] == [14, 4], "see log")]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
