#!/usr/bin/env python3
"""Criteria for probes/r23u_cost_probe.py."""
TITLE = "Moves to RAM and back, plain and checked, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _h(obs): return obs.get("head") or {}
def gates(obs): h = _h(obs); return [("on by default here", bool(h.get("wanted_by_default")), ""), ("planted faults repaired", h.get("planted") == {"copied_again": 2, "right": True}, str(h.get("planted")))]
def head_is_worse(base, head): return False, "measurement"
def table(obs): return "\n".join(["| checked | to RAM s | back s | right |", "|---|---|---|---|"] + [f"| {x['checked']} | {x['out_s']} | {x['back_s']} | {x['right']} |" for x in _h(obs).get("moves") or []])
