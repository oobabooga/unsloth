#!/usr/bin/env python3
"""Criteria for probes/r34d_probe.py: every picture was made; what is white is read from the table."""
TITLE = "Radeon 8060S, Vulkan: which part makes a Z-Image picture white"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error") and not h.get("cut"), str([h.get("error"), h.get("cut")])), ("every run gave a picture", bool(R) and all("mean" in x for x in R), str([(x["name"], x.get("error", "")[:150]) for x in R if "mean" not in x]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "\n".join(["| run | mean | spread | white | s |", "|---|---|---|---|---|", *[f"| {x['name']} | {x.get('mean')} | {x.get('std')} | {x.get('white')} | {x.get('s')} |" for x in (obs.get("head") or {}).get("runs") or []]])
