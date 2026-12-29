#!/usr/bin/env python3
"""Criteria for probes/r38s_h3_probe.py: main answers HTTP 500 to a spoken reference video without PyTorch, the branch renders it with sound."""
TITLE = "MiniMax-H3 with a spoken reference video, install without PyTorch, gfx1151 Windows"
MODE = "differential"
NEEDS = ["gpu"]
def _x(o): return ((o or {}).get("asks") or {}).get("spoken_video") or {}
def gates(obs):
    q = {k: o or {} for k, o in obs.items()}
    return [("server ran without PyTorch", all(o.get("torch_found") is False for o in q.values()), str({k: o.get("torch_found") for k, o in q.items()})),
            ("model loaded in the native engine", all((o.get("model") or {}).get("loaded") and (o.get("model") or {}).get("engine") == "sd_cpp" for o in q.values()), str({k: (o.get("model"), o.get("load_error"), o.get("error")) for k, o in q.items()})[:900]),
            ("each side ran its own code", (q.get("base") or {}).get("branch_code") is False and (q.get("head") or {}).get("branch_code") is True, str({k: o.get("branch_code") for k, o in q.items()}))]
def base_shows_defect(o):
    x = _x(o); return x.get("status") == 500, f"HTTP {x.get('status')}: {x.get('error')}"
def head_is_fixed(o):
    x = _x(o); ok = bool(x.get("done")) and x.get("frames") == 124 and x.get("audio_streams") == 1 and x.get("loud_db", -99) > -45 and x.get("picture_std", 0) > 10
    return ok, str({k: v for k, v in x.items() if k != "answer"})[:700]
def table(obs):
    rows = ["| side | HTTP | seconds | frames | size | sound s | loud / quiet dBFS | result |", "|" + "---|" * 8]
    for k, o in obs.items():
        x = _x(o); rows.append(f"| {k} | {x.get('status')} | {x.get('s')} | {x.get('frames')} | {x.get('size')} | {x.get('audio_s')} | {x.get('loud_db')} / {x.get('quiet_db')} | {str(x.get('error') or 'rendered')[:200].replace('|', '/')} |")
    return "\n".join(rows)
