#!/usr/bin/env python3
"""Criteria for probes/r32nm_probe.py: every picture was made; the memory is read from the table."""
TITLE = "Radeon 8060S, Vulkan: memory above the weights with reference pictures"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []
    return [("the probe ended by itself", "min" in h and not h.get("error") and not h.get("cut"), str([h.get("error"), h.get("cut")])), ("every run gave a picture", bool(R) and all(x.get("picture") for x in R), str([(x["name"], x.get("error", "")[:150]) for x in R if not x.get("picture")]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return '\n'.join(['| run | above the weights MiB | s |', '|---|---|---|', *[f"| {x['name']} | {x.get('above_mib')} | {x.get('s')} |" for x in (obs.get('head') or {}).get('runs') or []]])
