#!/usr/bin/env python3
"""Criteria for probes/r38sctl_probe.py: both clips without a reference sound were made; what their sound holds is judged afterwards."""
TITLE = "MiniMax-H3 references without sound, 20 steps: what is in the sound track"
MODE = "differential"
NEEDS = ["gpu"]
CLIPS = ("pictures", "silent_video")
def gates(obs):
    h = obs.get("head") or {}
    return [("server ran without PyTorch", h.get("torch_found") is False, str(h.get("torch_found"))), ("model loaded on the card", (h.get("model") or {}).get("device") == "vulkan", str((h.get("model"), h.get("load_error"), h.get("error")))[:900])]
def base_shows_defect(o): return bool((o or {}).get("skipped")), "not run on purpose"
def head_is_fixed(o):
    q = (o or {}).get("asks") or {}; return all((q.get(n) or {}).get("done") and q[n].get("audio_streams") == 1 for n in CLIPS), str({n: {k: v for k, v in (q.get(n) or {}).items() if k != "answer"} for n in CLIPS})[:900]
def table(obs):
    q = (obs.get("head") or {}).get("asks") or {}
    return "\n".join(["| clip | seconds | frames | loud / quiet dBFS | result |", "|---|---|---|---|---|"] + [f"| {n} | {x.get('s')} | {x.get('frames')} | {x.get('loud_db')} / {x.get('quiet_db')} | {str(x.get('error') or 'rendered')[:200]} |" for n, x in q.items()])
