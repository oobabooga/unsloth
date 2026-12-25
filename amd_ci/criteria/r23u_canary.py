#!/usr/bin/env python3
"""Criteria for probes/r23u_canary_probe.py: a measurement; every finished run must see its planted change."""
TITLE = "Other RAM of the program beside copies from the GPU, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _r(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): D = [x for x in _r(obs) if x.get("done")]; return [("planted change seen in every run", bool(D) and all(x.get("planted_seen") for x in D), str(len(D)))]
def head_is_worse(base, head): return False, "measurement"
def table(obs): return "\n".join(["| arm | exit | weights wrong | lowest RAM MiB | changed canaries per check |", "|---|---|---|---|---|"] + [f"| {x['arm']} | {x['rc']} | {x.get('wrong_short')} | {x.get('low_mib')} | {[len(c['changed']) for c in x.get('checks') or []]} |" for x in _r(obs)])
