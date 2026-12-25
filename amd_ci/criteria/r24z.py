#!/usr/bin/env python3
"""Criteria for probes/r24z_probe.py."""
TITLE = "MiniMax-H3 video on gfx1151: a LoRA taken out of the loaded model and put back"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def gates(obs):
    h = obs.get("head") or {}; v = h.get("verdict") or {}
    return [("trees", h.get("trees") == {"head": True, "base": False}, str(h.get("trees"))), ("arms ran", bool(v) and not h.get("error"), str((h.get("error"), [x.get("error") for x in h.get("runs") or []]))[:600]), ("bars", v.get("PASS") is True, str(v)[:600])]


def head_is_worse(base, head): return False, "see the bars"


def table(obs):
    h = obs.get("head") or {}
    return "\n".join([str(h.get("verdict")), "", "| server | loads (s, LoRAs) | clips (name, s, later step s, frames) |", "|---|---|---|"] + [f"| {x['arm']} | {[(l['s'], len(l.get('specs') or [])) for l in x.get('loads') or []]} | {[(c['name'], c['s'], c.get('later_step_s'), c.get('frames')) for c in x['clips']]} |" for x in h.get("runs") or []])
