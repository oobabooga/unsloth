#!/usr/bin/env python3
"""Criteria (diagnostic): SFL LoRA recipe study on gfx1151. The study's own table is the evidence, read by hand."""
from __future__ import annotations

import os

TITLE = "SFL: short LoRA recipe study, 16-bit (Qwen3-0.6B, 60 steps)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia"]


def _ok(o):
    return [r for r in (o or {}).get("runs") or [] if not r.get("error")]


def gates(obs):
    out = []
    for n in ("base", "head"):
        o = obs.get(n) or {}
        ck = os.path.normpath(str(o.get("checkout") or "?"))
        files = {str((r.get("versions") or ["", ""])[1]) for r in _ok(o)}
        out.append((f"{n} trained with its own unsloth", bool(files) and all(os.path.normpath(f).startswith(ck) for f in files),
                    ", ".join(sorted(files))[:300] or "no run"))
    return out


def head_is_worse(base, head):
    n = len(_ok(head))
    return n < 2, f"{n} finished runs at head, driver rc {(head or {}).get('drive_rc')}"


def table(obs):
    return "\n\n".join(f"{n}\n\n```\n{(o or {}).get('drive_log', '')[-9000:]}\n```" for n, o in obs.items() if isinstance(o, dict) and not n.startswith("_"))
