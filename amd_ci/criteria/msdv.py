#!/usr/bin/env python3
"""Criteria for probes/msdv_probe.py: measurement only."""
TITLE = "LTX-2.5 video decode on Vulkan: whole, in frame tiles, in picture tiles, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def gates(obs):
    h = obs.get("head") or {}; return [("probe finished", bool(h.get("done")), str(h.get("error"))[-500:]), ("a clip was decoded", any(c.get("frames") for c in h.get("cells") or []), "")]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def table(obs):
    o = ["| cell | size | s | decode s | tiles | GTT MiB | result |", "|---|---|---|---|---|---|---|"]
    for c in (obs.get("head") or {}).get("cells") or []: o.append(f"| {c['name']} | {c['size']} | {c.get('s')} | {c.get('decode_s')} | {c.get('tiles')} | {c.get('gtt_peak')} | {str(c.get('error') or {k: c.get(k) for k in ('frames', 'mad', 'psnr', 'same')})[:200].replace('|', '/')} |")
    return "\n".join(o)
