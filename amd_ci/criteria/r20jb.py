#!/usr/bin/env python3
"""Criteria for probes/r20jb_probe.py: every arm ran in the format it names. The pictures are compared elsewhere."""
TITLE = "R20j: undistilled Z-Image on gfx1151, 8 prompts in 16 bits (R), INT8 weights (W), INT8 multiplies (H), both converted at load"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]
WANT = {"R": 8, "W": 8, "H": 8}


def _ok(x):
    q = (x.get("status") or {}).get("transformer_quant"); wo = any("int8 weight-only" in l for l in x.get("events") or [])
    return len(x.get("s") or []) == WANT[x["arm"]] and (q == "int8") == (x["arm"] in "WH") and wo == (x["arm"] == "W")


def gates(obs):
    runs = (obs.get("head") or {}).get("runs") or []; return [("every arm valid", len(runs) == 3 and all(map(_ok, runs)), str([(x["arm"], _ok(x), x.get("error")) for x in runs])[:400])]


def head_is_worse(base, head): return False, "one tree only"


def table(obs):
    h = obs.get("head") or {}; return "| arm | load s | pictures s | format |\n|---|---|---|---|\n" + "\n".join(f"| {x['arm']} | {x.get('load_s')} | {x.get('s')} | {x.get('status')} {x.get('error') or ''} |" for x in h.get("runs") or [])
