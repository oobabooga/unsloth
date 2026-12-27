#!/usr/bin/env python3
"""Criteria for probes/r28k_probe.py: every clip was finished and the limit was really there."""
TITLE = "MiniMax-H3 GGUF on Vulkan with the RAM of a 32 GB PC, or less, its text encoder freed before the denoiser, gfx1151"
MODE = "regression"
NEEDS = ["gpu"]
def _c(obs): return (obs.get("head") or {}).get("cells") or []
def gates(obs):
    h = obs.get("head") or {}; c = _c(obs)
    return [("cells ran", bool(c) and bool(h.get("done")), str(h.get("error"))[-400:]), ("a clip without a limit was finished", any(x["cell"][0] == "N" and x["rc"] == 0 and x["clip_sha"] for x in c), str([(x["cell"], x["rc"]) for x in c])), ("the limit was read back", all(x.get("limit_seen") and x.get("least_free_gib") is not None for x in c if x["cell"][0] in "MRSQ"), "")]
def head_is_worse(base, head): return not head.get("done"), str(head.get("error") or "measured")[-600:]
def table(obs):
    o = ["| cell | rc | wall s | s per step | GiB read per step | read in all | swap peak GiB | least free GiB | own RAM peak | card + shared peak | clip | card + own at once | two clips of one server |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in _c(obs): o.append(f"| {x['cell']} | {x['rc']} | {x['wall_s']} | {x['step_s']} | {x['read_per_step_gib']} | {x['read_total_gib']} | {x['cg_swap_peak']} | {x['least_free_gib']} | {x['peak_anon']} | {x['vram_peak']} + {x['gtt_peak']} | {x['clip_sha']} | {x.get('sum_peak')} | {x.get('two')} |")
    return "\n".join(o)
