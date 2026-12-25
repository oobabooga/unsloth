#!/usr/bin/env python3
"""Criteria for probes/r21n_probe.py: every arm is valid and every clip is there; picture and sound are scored later over all jobs together."""
TITLE = "MiniMax-H3 video with a LoRA on gfx1151: clips for the INT8 attention comparison"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def gates(obs):
    h = obs.get("head") or {}; q = h.get("runs") or []; want = 3 if h.get("job") == "cell" else 16
    return [("trees differ only in the attention change", h.get("trees") == {"head": False, "base": True} and h.get("load_fix") is True, str((h.get("trees"), h.get("differ")))[:300]),
            ("arms valid", bool(q) and all(not x.get("error") and (x.get("load") or {}).get("int8_attention") is x.get("want") for x in q), str({x["arm"]: ((x.get("load") or {}).get("int8_attention"), x.get("error")) for x in q})[:600]),
            ("all clips made", h.get("clips") == want, f"{h.get('clips')} of {want}, {h.get('error')}")]


def head_is_worse(base, head): return False, "clips only, scored outside"


def table(obs):
    h = obs.get("head") or {}; L = ["| arm | load s | INT8 attention | LoRA | clips (name, seed, seconds) | error |", "|---|---|---|---|---|---|"]
    return "\n".join(L + [f"| {x['arm']} | {(x.get('load') or {}).get('s')} | {(x.get('load') or {}).get('int8_attention')} | {(x.get('load') or {}).get('fuse')} | {[(c['name'], c['seed'], c['s']) for c in x['clips']]} | {(x.get('error') or '')[:200]} |" for x in h.get("runs") or []])
