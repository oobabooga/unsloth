#!/usr/bin/env python3
"""Criteria for probes/r32s_probe.py."""
TITLE = "Radeon 8060S: a maker's NVFP4 picture file in a default install"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; R = {x["name"]: x for x in h.get("runs") or []}; m, p = R.get("main") or {}, R.get("patch") or {}; code = lambda x, k: (x.get(k) or [None])[0]
    return [("the probe ended by itself", "min" in h and not h.get("error"), str(h.get("error"))), ("main refuses the file", code(m, "load") == 400 and "NVFP4 is disabled" in str(m.get("load")), str(m.get("load"))[:200]), ("the patch loads it", code(p, "load") == 200 and not p.get("error"), str(p.get("load"))[:200] + str(p.get("error"))), ("three pictures", len(p.get("pictures") or []) == 3 and all(q[1] > 15 for q in p["pictures"]), str(p.get("pictures"))), ("the own hosted file stays refused", code(m, "own") == code(p, "own") == 400, f"{code(m, 'own')} {code(p, 'own')}")]


def head_is_worse(base, head): return False, "measurement"
def table(obs): return "see the artifacts"
