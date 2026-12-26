#!/usr/bin/env python3
"""Criteria for probes/r27vf_probe.py: every server made its clips, raw frames of every pair were compared, and the new decode ran in the changed arm only."""
TITLE = "MiniMax-H3 video decode: raw frames against main, gfx1151"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
def runs(obs): return [r for s in ("base", "head") for r in (obs.get(s) or {}).get("runs") or []]
def gates(obs):
    h = obs.get("head") or {}; r = [x for x in runs(obs) if x.get("clips")]; new = lambda x: "h3_vae_late_bias" in str((x.get("status") or {}).get("speed_optims"))
    return [("all servers and pairs", bool(h.get("done")), str([x.get("error") for x in runs(obs)] + [h.get("pairs missing"), h.get("no time"), h.get("error")])[:700]), ("the new decode ran in the changed arm only", {x["arm"] for x in r} == {"main", "change"} and all(new(x) == (x["arm"] == "change") for x in r), str([(x["arm"], new(x)) for x in r]))]
def head_is_worse(base, head):
    q = {k: v["raw"]["lpips mean"] for k, v in (head.get("score") or {}).items() if "raw" in v and "main against change" in k}; return any(v > 0.01 for v in q.values()), f"raw frames, LPIPS: {q}"
def table(obs):
    o = ["| pair | latents same | raw LPIPS mean / worst frame | raw PSNR, largest difference | mp4 LPIPS mean / worst |", "|---|---|---|---|---|"]
    for k, v in ((obs.get("head") or {}).get("score") or {}).items(): r, m = v.get("raw") or {}, v.get("mp4") or {}; o.append(f"| {k} | {v.get('latents same')} | {r.get('lpips mean')} / {r.get('lpips worst frame')} | {r.get('psnr')}, {r.get('max')} | {m.get('lpips mean')} / {m.get('lpips worst frame')} |")
    o += ["", "| arm | load s | lowest available RAM GiB | clip: decode s / clip s |", "|---|---|---|---|"]
    for x in runs(obs): o.append(f"| {x['arm']} | {x.get('load_s')} | {x.get('lowest')} | {', '.join(str(n) + ': ' + str(c.get('decode_video_s')) + ' / ' + str(c.get('s')) for n, c in (x.get('clips') or {}).items())} |")
    return "\n".join(o)
