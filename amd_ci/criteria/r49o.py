#!/usr/bin/env python3
"""Criteria for probes/r49o_probe.py: a table per start. A measurement: it passes when the starts ran."""
TITLE = "Commit memory of the picture engine on Windows, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _s(obs): return (obs.get("head") or {}).get("rows") or []
def gates(obs): return [("starts ran", len(_s(obs)) >= 6, str(len(_s(obs)))), ("a picture", any(x.get("drew") == 2 for x in _s(obs)), "")]
def head_is_worse(base, head): return False, "measured"
def table(obs):
    k = ("model", "arm", "limit", "drew", "peak", "rule", "over_rule", "s", "params", "error")
    return "\n".join(["| " + " | ".join(k) + " |", "|" + "---|" * len(k)] + ["| " + " | ".join(str(x.get(q, ""))[:160] for q in k) + " |" for x in _s(obs)] + ["", str((obs.get("head") or {}).get("host"))])
