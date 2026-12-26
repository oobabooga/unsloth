#!/usr/bin/env python3
"""Criteria for probes/r27m_probe.py: whole decodes were measured and the INT8 multiplies ran on the kernels."""
TITLE = "MiniMax-H3 video decoder alone, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    h = obs.get("head") or {}; f = (h.get("full") or {}).get("space") or {}
    return [("whole decodes measured", len(f) > 2, str(h.get("errors"))[:500]), ("INT8 kernels ran", bool(h.get("rdna")) and (f.get("one int8 half attn8 half") or {}).get("int8 calls", 0) > 0, str(h.get("notes"))[:400])]
def head_is_worse(base, head): return not head.get("done"), "measured"
def table(obs):
    h = obs.get("head") or {}; o = ["| clip | arm | s | peak GiB | to base | to source |", "|---|---|---|---|---|---|"]
    for c, x in (h.get("full") or {}).items():
        for n, r in x.items(): o.append(f"| {c} | {n} | {r.get('s')} | {r.get('peak above the weights GiB')} | {r.get('to base')} | {r.get('to source')} |")
    return "\n".join(o)
