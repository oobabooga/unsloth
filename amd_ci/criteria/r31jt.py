#!/usr/bin/env python3
"""Criteria for probes/r31jt_probe.py."""
TITLE = "FLUX.1 dev in plain diffusers, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _r(o): return (o.get("head") or {}).get("runs") or []
def gates(obs): return [("every picture was made", bool(_r(obs)) and not any(x.get("error") for x in _r(obs)), str((obs.get("head") or {}).get("error"))[-900:])]
def head_is_worse(base, head): return False, "measured"
def table(obs): return "\n".join(["| variant | s | text tokens |", "|---|---|---|", *(f"| {x['arm']} | {x.get('s')} | {x.get('txt')} |" for x in _r(obs))])
