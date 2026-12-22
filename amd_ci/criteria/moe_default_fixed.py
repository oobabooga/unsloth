#!/usr/bin/env python3
"""Do the default LoRA targets train both MoE expert stacks of tiny Zaya and Muse Spark on the GPU?"""
import math

TITLE = "default MoE LoRA targets on a GPU, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
MODELS = {"zaya": ["down_proj"], "muse_spark": ["gate_up_proj"]}
BOTH = ["down_proj", "gate_up_proj"]
CELLS = [f"{m}|4bit={q}" for m in MODELS for q in (False, True)]


def env(o):
    if not o or o.get("_missing_output") or o.get("_parse_error") or o.get("_probe_rc") not in (None, 0):
        return "probe wrote no usable observation"
    if not o.get("hip") or not o.get("gpu"):
        return "no ROCm GPU"
    if not o.get("has_models"):
        return f"transformers {o.get('transformers')} has no Zaya / Muse Spark"
    return ""


def trained(c, want):
    c = c or {}
    ls = c.get("losses") or []
    return (c.get("wrapped") == want and len(ls) == 3 and all(math.isfinite(x) for x in ls) and c.get("finite") is True
            and c.get("expert_lora", 0) > 0 and c.get("expert_tensors_with_grad") == c.get("expert_lora"))


def gates(obs):
    out = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        out.append((f"{s}: ROCm GPU", not env(o), env(o) or f"torch {o.get('torch')} {o.get('arch')} transformers {o.get('transformers')}"))
    return out


def table(obs):
    rows = ["| state | cell | result |", "|---|---|---|"]
    for s in ("base", "head", "merge"):
        for k in CELLS:
            rows.append(f"| {s} | {k.replace('|', ' ')} | {str(((obs.get(s) or {}).get('cells') or {}).get(k)).replace('|', '/')} |")
    return "\n".join(rows)


def base_shows_defect(o):
    bad = [k for k in CELLS if not trained((o.get("cells") or {}).get(k), MODELS[k.split("|")[0]])]
    return not bad


def head_is_fixed(o):
    bad = [k for k in CELLS if not trained((o.get("cells") or {}).get(k), BOTH)]
    return not bad
