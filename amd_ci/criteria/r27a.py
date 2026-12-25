#!/usr/bin/env python3
"""Criteria for probes/r27a_probe.py."""
TITLE = "Stored text encoder check after a restart, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _s(obs, side): return [x for x in (obs.get("head") or {}).get("rows") or [] if x["arm"] == side and x["ran"]]
def gates(obs): return [("both sides ran", bool(_s(obs, "base")) and bool(_s(obs, "head")), "")]
def head_is_worse(base, head):
    s = _s({"head": head}, "head"); miss = [f"start {x['start']} {x['model']}" for x in s if not x["hit"] and (x["start"] or x["model"] != "load1")]
    return bool(miss) or not s, ("checked again: " + ", ".join(miss)) if miss else f"{len(s)} loads, one check"
def table(obs):
    return "\n".join(["| side | start | load | from the store | entries | load s |", "|---|---|---|---|---|---|"] + [f"| {x['arm']} | {x['start']} | {x['model']} | {x['hit']} | {x['entries']} | {x['load_s']} |" for s in ("base", "head") for x in _s(obs, s)])
