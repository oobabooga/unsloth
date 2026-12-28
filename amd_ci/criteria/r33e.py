#!/usr/bin/env python3
"""Criteria for probes/r33e_probe.py: the self-test hung and has native stacks; everything else is judged afterwards."""
TITLE = "Radeon 8060S, Windows: does the process end after its last line?"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows"]


def gates(obs):
    h = obs.get("head") or {}; R = h.get("runs") or []; s = [x for x in R if x["kind"] == "hold"]
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("the self-test hangs and its stacks are read", all(x.get("hung") and isinstance(x.get("native"), list) and any(len(l) > 3 for _, l in x["native"]) for x in s) and bool(s), str(len(s)))]


def head_is_worse(base, head): return False, "measurement"
def table(obs):
    R = (obs.get("head") or {}).get("runs") or []; k = {}
    for x in R: k.setdefault(x["kind"], []).append(x)
    return "\n".join(["| kind | starts | hung | longest end s |", "|---|---|---|---|"] + [f"| {a} | {len(v)} | {sum(bool(x.get('hung')) for x in v)} | {max(x['end_s'] for x in v)} |" for a, v in k.items()])
