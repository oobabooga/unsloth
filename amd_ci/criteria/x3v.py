#!/usr/bin/env python3
"""Criteria for probes/x3v_probe.py: every decode ended; the times are judged by hand."""
TITLE = "Radeon 8060S: LTX-2.5 clip decode with little free memory, whole against tiles"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("rows") or []
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("every decode ended", bool(R) and all("s" in x for x in R), str([x for x in R if "s" not in x][:3]))]


def head_is_worse(base, head): return False, "measurement"
def table(obs):
    R = (obs.get("head") or {}).get("rows") or []
    return "\n".join(["| free MiB | arm | s | plan | peak MiB | oom |", "|---|---|---|---|---|---|", *[f"| {x.get('free')} | {x['arm']} | {x.get('s')} | {x.get('inner')} | {x.get('peak')} | {x.get('oom')} |" for x in R]])
