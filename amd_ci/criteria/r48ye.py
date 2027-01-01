#!/usr/bin/env python3
"""Criteria for probes/r48ye_probe.py: every chat answered; the counts are read from the numbers."""
TITLE = "Chat: a clip that starts on the chat's picture, asked for by the chat model itself"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("all servers ran", bool(R) and not [x for x in R if x.get("error")], str([(x["tree"], x.get("error")) for x in R if x.get("error")])),
            ("every clip came", all(x.get("cases", {}).get(n, {}).get("frames") for x in R for n in ("photo", "drawn")), "see log")]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
