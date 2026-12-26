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
    o = ["| arm | load s | available RAM lost at most GiB | private after load / rest GiB | clip: decode s / clip s |", "|---|---|---|---|---|"]
    for x in (obs.get("head") or {}).get("runs") or []: o.append(f"| {x['arm']} | {x.get('load_s')} | {x.get('lost at most')} | {(x.get('loaded') or {}).get('private')} / {(x.get('after rest') or {}).get('private')} | {', '.join(f'{n}: {c.get("decode_video_s")} / {c.get("s")}' for n, c in (x.get('clips') or {}).items())} |")
    return "\n".join(o)
