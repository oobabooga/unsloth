#!/usr/bin/env python3
"""Criteria for probes/r31fc_probe.py: a table of copy rates."""
TITLE = "Copies from RAM to the GPU, gfx1151, Windows"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _r(o): return (o.get("head") or {}).get("runs") or []
def gates(obs): return [("measured", bool(_r(obs)) and all(x.get("rates") for x in _r(obs)), str([x.get("err") for x in _r(obs)])[:900])]
def head_is_worse(base, head): return False, "measured"
def table(obs):
    k = sorted({k for x in _r(obs) for k in (x.get("rates") or {})}); return "\n".join(["| GB/s | " + " | ".join(x["name"] for x in _r(obs)) + " |", "|---" * (1 + len(_r(obs))) + "|", *(f"| {n} | " + " | ".join(str((x.get("rates") or {}).get(n)) for x in _r(obs)) + " |" for n in k)])
