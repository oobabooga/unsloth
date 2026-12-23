#!/usr/bin/env python3
"""Criteria for probes/te_rope_probe.py: base rounds the text encoder's position table, head keeps fp32 and is closer to the fp32 encoder."""
TITLE = "Ideogram 4 fp8 text encoder: position table"
MODE = "differential"
NEEDS = ["gpu", "rocm", "nvidia"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for n, o in _states(obs).items():
        out += [(f"{n}: a ROCm GPU", bool(o.get("gpu")) and o.get("hip") not in (None, "None"), str(o.get("gpu"))), (f"{n}: weights downloaded", o.get("fetch_rc") == 0, str(o.get("fetch"))[-200:]), (f"{n}: table read", bool(o.get("table")), str(o.get("table") or o.get("table_err") or o.get("error"))[-300:])]
    return out


def base_shows_defect(base):
    return "torch.bfloat16" in (base.get("table") or {}).values()


def head_is_fixed(head):
    return set((head.get("table") or {}).values()) == {"torch.float32"} and (head.get("score") or {}).get("verdict") == "PASS"


def table(obs):
    h = obs.get("head") or {}; t = h.get("te") or {}
    return f"features, distance to fp32: main {t.get('mean_main')}, fix {t.get('mean_fix')}, repeat {t.get('mean_aa')}\n\nscore: {h.get('score')}\n\njob rc {h.get('job_rc')}\n\n```\n{h.get('job_tail')}\n```"
