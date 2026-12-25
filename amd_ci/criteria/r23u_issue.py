#!/usr/bin/env python3
"""Criteria for probes/r23u_issue_probe.py: a measurement."""
TITLE = "Tensors that go to RAM and back, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _r(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("the script ended by itself", all(x["rc"] in (0, 1) for x in _r(obs)), str([x["out"][-200:] for x in _r(obs) if x["rc"] not in (0, 1)])[:900])]
def head_is_worse(base, head): return False, "measurement"
def table(obs): return "\n".join(["| arm | exit code |", "|---|---|"] + [f"| {x['arm']} | {x['rc']} |" for x in _r(obs)])
