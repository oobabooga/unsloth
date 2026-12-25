#!/usr/bin/env python3
"""Criteria for probes/r26b_probe.py: every size was timed."""
TITLE = "flash attention per picture at batch 1, 2, 4 on gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _h(obs): return obs.get("head") or {}
def gates(obs): return [("probe ran", bool(_h(obs).get("rows")), "")]
def head_is_worse(base, head): return not head.get("done"), "; ".join(head.get("errors") or []) or "all measured"
def table(obs):
    rows = _h(obs).get("rows") or []; names = list(rows[0]["ms"]) if rows else []
    return "\n".join(["ms per picture, median of 9", "| heads | tokens | batch | " + " | ".join(names) + " |", "|" + "---|" * (3 + len(names))] + [f"| {x['heads']} | {x['tokens']} | {x['batch']} | " + " | ".join(str(x["ms"].get(n, ["-"])[0]) for n in names) + " |" for x in rows] + [str(_h(obs).get("errors") or "no errors")])
