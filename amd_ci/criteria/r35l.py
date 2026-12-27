#!/usr/bin/env python3
"""Criteria for probes/r35l_probe.py: every start ran; the numbers are judged afterwards."""
TITLE = "Radeon 8060S: how soon a video download plan and a video load are answered, two trees"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("no start failed or was cut", bool(R) and not [x for x in R if x.get("error") or x.get("cut")], str([(x["name"], str(x.get("error"))[:200]) for x in R if x.get("error") or x.get("cut")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
