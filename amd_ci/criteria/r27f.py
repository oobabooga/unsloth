#!/usr/bin/env python3
"""Criteria for probes/r27f_probe.py: every number of tiles was decoded."""
TITLE = "MiniMax-H3 video decoder, 1 to 4 tiles per call, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def _h(obs): return obs.get("head") or {}
def gates(obs): return [("probe ran", bool(_h(obs).get("rows")), str(_h(obs).get("error"))[-300:])]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "all measured")[-600:]
def table(obs):
    o = ["mean difference from 4 tiles per call, of 255", "| clip | tiles | s | per call | decoder | after H.264 | first frame after H.264 |", "|" + "---|" * 7]
    return "\n".join(o + [f"| {r['clip']} | {r['arm']} | {r['s']} | {r['tiles_per_call']} | {r['raw']['mean']} (max {r['raw']['max']}) | {r['file']['mean']} | {r['file']['frame0']} |" for r in _h(obs).get("rows") or []])
