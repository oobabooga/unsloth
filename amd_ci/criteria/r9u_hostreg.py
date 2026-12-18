#!/usr/bin/env python3
"""Criteria (DIAGNOSTIC): R9u, hipHostRegister of a file-backed safetensors mapping on gfx1151 (judges
probes/r9u_hostreg_probe.py). Both states run the same probe; the observations are the result, read from obs_*.json.
"""

from __future__ import annotations

TITLE = "gfx1151: hipHostRegister of a mapped safetensors file, in-place GPU read vs copy placement"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu"]


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name}: probe ran on the GPU", not o.get("error") and bool(o.get("gpu")),
                    f"error {o.get('error')}, gpu {o.get('gpu')}, arch {o.get('arch')}"))
    return out


def _summary(o):
    return (f"register_works {o.get('register_works')} chosen {o.get('chosen')}; "
            f"steps {[(s.get('map'), s.get('flags'), s.get('rc'), s.get('checksum_ok')) for s in o.get('steps', [])]}")


def base_shows_defect(base):
    return True, "diagnostic: " + _summary(base)


def head_is_fixed(head, base = None):
    return True, "diagnostic: " + _summary(head)
