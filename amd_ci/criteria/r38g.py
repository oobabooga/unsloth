#!/usr/bin/env python3
"""Criteria for probes/r38g_probe.py: before the short encoder file was refused; now the pipeline reads the same values from it as from the full encoder."""
TITLE = "FLUX.2-dev text encoder with 30 of 40 layers, gfx1151"
MODE = "regression"
NEEDS = []
def _e(o): return (o or {}).get("encoders") or {}
def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}
    return [("no error", not (b.get("error") or h.get("error")), str([b.get("error"), h.get("error")])[-600:]),
            ("base refuses the file", bool((_e(b).get("short_file") or {}).get("refused")), str(_e(b))[:500]),
            ("the full encoder ran and its norm matters", bool((_e(h).get("full") or {}).get("sha")) and h.get("norm_would_change_it") is True, "")]
def head_is_worse(base, head):
    c = (head or {}).get("compare") or []; ok = len(c) == 2 and all(x["equal"] for x in c)
    return not ok, f"short file against full encoder: {c}"
def table(obs):
    return "\n".join(["| state | encoder | values |", "|---|---|---|"] + [f"| {s} | {n} | {str(x)[:600].replace('|', '/')} |" for s in ("base", "head") for n, x in _e(obs.get(s)).items()] + ["", str((obs.get("head") or {}).get("compare"))])
