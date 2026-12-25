#!/usr/bin/env python3
"""Criteria for probes/r22q_probe.py: every clip was made; the numbers are judged by hand."""
TITLE = "MiniMax-H3 on gfx1151: INT8 attention for references and long clips"
MODE = "regression"
NEEDS = ["gpu", "rocm", "nvidia"]


def gates(obs):
    h = obs.get("head") or {}; runs = h.get("runs") or []
    return [("every clip was made", bool(runs) and not h.get("bad") and not h.get("error"), str([(x["arm"], x.get("error"), [k.get("error") for k in x["clips"]]) for x in runs])[:800] + str(h.get("error")))]


def head_is_worse(base, head): return False, "numbers only"


def table(obs):
    L = ["| arm | clip | rows | first step s | second | later | peak GB |", "|---|---|---|---|---|---|---|"]
    for x in (obs.get("head") or {}).get("runs") or []:
        for k in x["clips"]:
            f = k.get("forwards") or []; L.append(f"| {x['arm']} | {k['name']} | {max([i['rows'] for i in f] or [0])} | {[i.get('s') for i in f[:1]]} | {[i.get('s') for i in f[1:2]]} | {k.get('later') or [i.get('s') for i in f[2:5]]} | {max([i.get('peak') or 0 for i in f] or [0]) / 1e9:.2f} |")
    return "\n".join(L)
