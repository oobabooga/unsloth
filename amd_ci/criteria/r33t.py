#!/usr/bin/env python3
"""Criteria for probes/r33t_probe.py: every server answered and every picture came; times are judged from the numbers."""
TITLE = "Radeon 8060S: several pictures in one chat reply, main against the change"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("all servers ran", bool(R) and not [x for x in R if x.get("error")], str([(x["tree"], x.get("error")) for x in R if x.get("error")])),
            ("every scripted picture came", all(len(m["pixels"]) == (4 if m["name"].startswith("four") else 1) for x in R if x.get("round") in (1, 2) for m in x.get("messages") or []), str([(x["tree"], m["name"], len(m["pixels"])) for x in R for m in x.get("messages") or []]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
