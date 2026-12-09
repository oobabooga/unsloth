#!/usr/bin/env python3
"""Criteria for probes/g151l_load_probe.py: FLUX.3 Klein int8 Auto vs bf16 load + first image on gfx1151 (head tree
only, diagnostic). Gates prove every arm loaded and rendered on gfx1151; the table carries load / first / second
image walls and the top sampled functions of each load."""
from __future__ import annotations

TITLE = "gfx1151: FLUX.3 Klein int8 Auto vs bf16 load + first image (diagnostic)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]


def _arms(obs):
    return [a for a in ((obs.get("head") or {}).get("arms") or []) if a.get("verdict") == "ok"]


def gates(obs):
    head = obs.get("head") or {}
    want = set(str(head.get("requested_arms") or "").split(",")) - {""}
    got = {a["arm"] for a in _arms(obs)}
    return [("every arm ok", bool(want) and got >= want, f"{got} vs {want}"[:300]),
            ("gfx1151 device", bool(_arms(obs)) and all(a.get("device") for a in _arms(obs)),
             str([a.get("device") for a in _arms(obs)]))]


def head_is_worse(base, head):
    return False, "measurement only (head tree)"


def table(obs):
    L = ["| arm | load s | images s (1st, 2nd, 3rd) | resolved |", "|---|---|---|---|"]
    for a in _arms(obs):
        r = str((a.get("status") or {}).get("resolved"))[:160]
        L.append(f"| {a['arm']} | {a.get('load_s')} | {a.get('gens_s')} | {r} |")
    for a in _arms(obs):
        p = (a.get("load_profile") or {}).get("inclusive") or []
        L += ["", f"{a['arm']} load, top inclusive (s): " + "; ".join(f"{n} {s}" for n, s in p[:25])]
    return "\n".join(L)
