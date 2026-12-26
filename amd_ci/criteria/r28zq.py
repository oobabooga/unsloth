#!/usr/bin/env python3
"""Criteria for probes/r28zq_probe.py: every cell rendered its whole clip."""
TITLE = "MiniMax-H3 on Vulkan: whole clips of one prompt with different weight files, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _c(obs): return (obs.get("head") or {}).get("cells") or []
def gates(obs):
    h = obs.get("head") or {}; c = _c(obs); n = (h.get("args") or {}).get("steps"); want = len(((h.get("args") or {}).get("cells") or "").split(","))
    return [("probe finished", bool(h.get("done")), str(h.get("error"))[-400:]), ("every clip whole", len(c) == want and all(x["rc"] == 0 and x["steps_seen"] == n and x["clip"].get("frames") for x in c), str([(x["cell"], x["rc"], x["steps_seen"], x["clip"]) for x in c]))]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def table(obs):
    o = ["| cell | median s per step | clip s | card + shared GiB | busy % before | video | sound |", "|---|---|---|---|---|---|---|"]
    for x in _c(obs):
        m = sorted(x["step_s"]); o.append(f"| {x['cell']} | {m[len(m) // 2] if m else None} | {x['clip_s']} | {x['card_and_shared_gib']} | {max(x['busy_before'])} | {x['clip'].get('video_sha', x['clip'])} | {x['clip'].get('sound_sha')} |")
    return "\n".join(o)
