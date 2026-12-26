#!/usr/bin/env python3
"""Criteria for probes/r28u_probe.py: every cell reached its last step."""
TITLE = "MiniMax-H3 GGUF on Vulkan, seconds per step of UD-Q3_K_XL and Q4_K, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _c(obs): return (obs.get("head") or {}).get("cells") or []
def gates(obs):
    h = obs.get("head") or {}; c = _c(obs); n = h.get("args", {}).get("steps")
    return [("probe finished", bool(h.get("done")), str(h.get("error"))[-400:]), ("four cells, all steps", len(c) == 4 and all(x["steps_seen"] == n and len(x["step_s"]) == n - 1 for x in c), str([(x["cell"], x["steps_seen"]) for x in c]))]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def table(obs):
    o = ["| cell | s per step (2 and on) | end of each step s | card + shared GiB | busy % before |", "|---|---|---|---|---|"]
    for x in _c(obs): o.append(f"| {x['cell']} | {x['step_s']} | {x['step_end_s']} | {x['card_and_shared_gib']} | {max(x['busy_before'])} |")
    m = (obs.get("head") or {}).get("mm") or {}
    return "\n".join(o) + f"\n\nmatmul of one block, ms by type: {m.get('block_ms')}, by file: {m.get('block_file_ms')}"
