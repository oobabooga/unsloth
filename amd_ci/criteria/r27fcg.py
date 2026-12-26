#!/usr/bin/env python3
"""Criteria for probes/r27fcg_probe.py: the limited process ran and its RAM copies went to swap."""
TITLE = "GPU to RAM copies while only one process is short of memory, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _r(obs): return [x for x in (obs.get("head") or {}).get("runs") or [] if x.get("rounds")]
def gates(obs): h = obs.get("head") or {}; return [("limited runs with swap", any(q["swap_after_out_gb"] > 1 for x in _r(obs) for q in x["rounds"][1:]), str(h.get("error") or h.get("runs"))[:500])]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def table(obs):
    o = ["| arm | runs | with wrong weights | swap GB after the move out |", "|---|---|---|---|"]
    for v, arm in [(v, a) for v in ("after", "quiet", "wide") for a in ("plain", "setting")]:
        x = [r for r in _r(obs) if r["arm"] == arm and r["v"] == v]; o.append(f"| {v} {arm} | {len(x)} | {sum(any(q.get('wrong') for q in r['rounds']) for r in x)} | {[r['rounds'][1]['swap_after_out_gb'] for r in x if len(r['rounds']) > 1]} |")
    return "\n".join(o)
