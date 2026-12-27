#!/usr/bin/env python3
"""Criteria for probes/r28ks_probe.py: every arm ran; the numbers are judged afterwards."""
TITLE = "Radeon 8060S: MiniMax-H3 GGUF through Studio, whole machine and a PC with 32 GB of RAM"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("only today's small PC was refused", bool(R) and all(bool(x.get("error")) == ("_main" in x["name"]) for x in R), str([(x["name"], x["error"][:200]) for x in R if x.get("error")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
