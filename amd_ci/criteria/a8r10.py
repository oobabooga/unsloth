#!/usr/bin/env python3
"""Criteria (diagnostic): a8 round 10 AMD items; judged by hand from out/*/a8r10 JSON (probes/a8r10_probe.py).
base_shows_defect / head_is_fixed only check that each state produced task observations."""

from __future__ import annotations

TITLE = "gfx1151: a8 round 10 (MIOpen seed, fp8 dequant pitch, Windows host-clock races, Linux wide-head VAE SDPA)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu"]


def _ok(o) -> bool:
    t = (o or {}).get("tasks") or {}
    return bool(t) and all(bool(v) for v in t.values())


def base_shows_defect(o) -> bool:
    return _ok(o)


def head_is_fixed(o) -> bool:
    return _ok(o)


def gates(obs: dict) -> list:
    return [(f"{s} observed", _ok(obs.get(s)), "tasks present") for s in ("base", "head") if s in obs]


def table(obs: dict) -> str:
    lines = ["| state | task | wall s |", "|---|---|---|"]
    for s in ("base", "head"):
        for t, w in ((obs.get(s) or {}).get("task_wall_s") or {}).items():
            lines.append(f"| {s} | {t} | {w:.0f} |")
    return "\n".join(lines)
