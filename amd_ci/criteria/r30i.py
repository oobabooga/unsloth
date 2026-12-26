#!/usr/bin/env python3
"""Criteria for probes/r30i_probe.py: every picture exists; the pictures are scored from the artifacts."""
TITLE = "FLUX.3 klein Q6_K in Studio, one set of starting numbers in two layouts, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _r(obs): return (obs.get("head") or {}).get("runs") or []
def gates(obs): return [("both arms finished", len(_r(obs)) == 2 and all(x.get("done") for x in _r(obs)), str([str(x.get("error"))[-400:] for x in _r(obs) if not x.get("done")]))]
def head_is_worse(base, head): return False, "measured"
def table(obs):
    o = ["| encoder | layout | prompt | s | noise | corr to picture layout | pixels |", "|" + "---|" * 7]
    for x in _r(obs):
        for k in x.get("pics") or []: o.append(f"| {x['encoder']} | {k['layout']} | {k['prompt']} | {k['s']} | {k['noise']['sha']} | {k['noise']['corr']} | {k['px']} |")
    return "\n".join(o)
