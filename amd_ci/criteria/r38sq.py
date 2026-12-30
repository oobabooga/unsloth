#!/usr/bin/env python3
"""Criteria for probes/r38sq_probe.py: both clips with a spoken reference video were made; what their sound holds is judged afterwards."""
TITLE = "MiniMax-H3: is the noise of Q2_K from the video file or from the text encoder"
MODE = "differential"
NEEDS = ["gpu"]
CLIPS = ("c_text_q2", "d_picture_q2")
def gates(obs):
    h = obs.get("head") or {}
    return [("server ran without PyTorch", h.get("torch_found") is False, str(h.get("torch_found"))), ("model loaded on the card", all(((h.get("models") or {}).get(n) or {}).get("device") == "vulkan" for n in CLIPS), str((h.get("models"), h.get("error")))[:900])]
def base_shows_defect(o): return bool((o or {}).get("skipped")), "not run on purpose"
def head_is_fixed(o):
    q = (o or {}).get("asks") or {}; return all((q.get(n) or {}).get("done") and q[n].get("audio_streams") == 1 for n in CLIPS), str({n: {k: v for k, v in (q.get(n) or {}).items() if k != "answer"} for n in CLIPS})[:900]
def table(obs):
    q = (obs.get("head") or {}).get("asks") or {}
    return "\n".join(["| clip | steps | seconds | frames | loud / quiet dBFS | result |", "|---|---|---|---|---|---|"] + [f"| {n} | {x.get('steps_used')} | {x.get('s')} | {x.get('frames')} | {x.get('loud_db')} / {x.get('quiet_db')} | {str(x.get('error') or 'rendered')[:200]} |" for n, x in q.items()])
