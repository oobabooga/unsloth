#!/usr/bin/env python3
"""Criteria for probes/r27vs_probe.py: every arm made a clip in a fresh server, and only the padded arms had padded weights."""
TITLE = "MiniMax-H3 under Windows: host memory of the padded decoder weights, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def gates(obs):
    h = obs.get("head") or {}; r = [x for x in h.get("runs") or [] if x.get("done")]; pitch = lambda x: "h3_vae_rocm_weight_pitch" in str((x.get("status") or {}).get("speed_optims"))
    return [("every arm made a clip", bool(h.get("done")), str([x.get("error") for x in h.get("runs") or []])[:600]), ("padded weights in the padded arms only", bool(r) and all(pitch(x) == x["arm"].startswith("pad") for x in r), str([(x["arm"], pitch(x)) for x in r]))]
def head_is_worse(base, head): return not head.get("done"), "measured"
def table(obs):
    o = ["| arm | load s | private after load GiB | machine available | private after clip | decode s | clip s |", "|---|---|---|---|---|---|---|"]
    for x in (obs.get("head") or {}).get("runs") or []: l, e = x.get("loaded") or {}, x.get("after the clip") or {}; o.append(f"| {x['arm']} | {x.get('load_s')} | {l.get('private')} | {l.get('machine available')} | {e.get('private')} | {x.get('decode_video_s')} | {x.get('clip_s')} |")
    return "\n".join(o)
