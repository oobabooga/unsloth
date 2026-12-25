#!/usr/bin/env python3
"""Criteria for probes/r21e2_probe.py."""
TITLE = "R21e part 2: a start with Triton off, then a start with Triton on in the same Studio folder"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def _runs(obs): return [x for x in (obs.get("head") or {}).get("runs") or [] if x["arm"] != "D"]
def _q(x): return (x.get("status") or {}).get("transformer_quant")


def gates(obs):
    h = obs.get("head") or {}; q = _runs(obs); ev = lambda x: " ".join(x.get("events") or [])
    return [("trees differ", h.get("trees") == {"base": False, "head": True}, str(h.get("trees"))),
            ("signed helper package is there", bool((h.get("dists") or {}).get("unsloth-triton-helper")), str(h.get("dists"))),
            ("every arm made its pictures", len(q) == 7 and not any(x.get("error") for x in q), str([(x["n"], x["arm"], x.get("error")) for x in q])),
            ("refused in T only", all(("R21E_REFUSED" in ev(x)) == (x["arm"] == "T") for x in q), "")]


def head_is_worse(base, head):
    q = [x for x in head.get("runs") or [] if x["arm"] != "D"]
    if not q: return False, "no runs"
    ref = q[0]; h = [x for x in q if x["arm"] == "C" and x["tree"] == "head"]
    return any(_q(x) != _q(ref) for x in h), "; ".join(f"{x['home']} {x['tree']} {x['arm']}: {_q(x)} load {x.get('load_s')} later {x['s'][1:]} pixels as reference {x['hash'] == ref['hash'][:len(x['hash'])]}" for x in q)


def table(obs):
    return "| n | folder | tree | arm | weights | load s | s | pixels |\n|---|---|---|---|---|---|---|---|\n" + "\n".join(f"| {x['n']} | {x['home']} | {x['tree']} | {x['arm']} | {_q(x)} | {x.get('load_s')} | {x['s']} | {x['hash'][:2]} |" for x in _runs(obs))
