#!/usr/bin/env python3
"""Criteria for probes/r27mw_probe.py: whole clips on both trees, the new decode only on the patched one."""
TITLE = "MiniMax-H3 whole clips, main against the patch, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    b, h = obs.get("base") or {}, obs.get("head") or {}; o = lambda s: str((s.get("status") or {}).get("speed_optims"))
    return [("both trees finished", bool(b.get("done") and h.get("done")), f"{b.get('error')} | {h.get('error')}"[:600]), ("the new decode ran on the patch only", all(k in o(h) and k not in o(b) for k in ("h3_vae_late_bias", "h3_vae_int8_attention")), (o(b) + " | " + o(h))[:700])]
def head_is_worse(base, head):
    d = {n: (c.get("decode_video_s"), (head["clips"].get(n) or {}).get("decode_video_s")) for n, c in base["clips"].items()}; return any(x is None or y is None or y > x for x, y in d.values()), str(d)
def table(obs):
    o = ["| clip | tree | steps | clip s | video decode s | decode to done s | peak MiB |", "|---|---|---|---|---|---|---|"]
    for t, d in (("base", obs.get("base") or {}), ("head", obs.get("head") or {}), ("head, 16-bit attention", (obs.get("head") or {}).get("plain") or {})):
        for n, c in (d.get("clips") or {}).items(): o.append(f"| {n} | {t} | {c.get('steps')} | {c.get('s')} | {c.get('decode_video_s')} | {c.get('decode_to_done_s')} | {c.get('peak_mib')} |")
    return "\n".join(o)
