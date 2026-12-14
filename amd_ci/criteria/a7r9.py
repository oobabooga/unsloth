#!/usr/bin/env python3
"""Criteria (diagnostic): a7 round 9 gfx1151 renders; judged by hand from out/*/a7r9 JSON (probes/a7r9_probe.py).
base_shows_defect / head_is_fixed only check that each state produced renders."""

from __future__ import annotations

TITLE = "gfx1151: a7 round 9 (Qwen-Image-2.1 ROCm live prepare_qkv, Krea-2 RDNA shared rotq)"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu"]


def _ok(o) -> bool:
    runs = (o or {}).get("runs") or []
    return bool(runs) and all((r.get("data") or {}).get("renders") for r in runs)


def base_shows_defect(o) -> bool:
    return _ok(o)


def head_is_fixed(o) -> bool:
    return _ok(o)


def gates(obs: dict) -> list:
    return [(f"{s} rendered", _ok(obs.get(s)), "every arm rendered") for s in ("base", "head") if s in obs]


def table(obs: dict) -> str:
    lines = ["| state | order | task | arm | rc | step ms med | sha |", "|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("runs") or []:
            rs = (r.get("data") or {}).get("renders") or []
            med = [x.get("step_ms_median") for x in rs if x.get("step_ms_median")]
            sha = rs[0].get("sha") if rs else None
            lines.append(f"| {s} | {r.get('order')} | {r.get('task')}@{r.get('w')} | {r.get('arm')} | {r.get('rc')} "
                         f"| {med} | {sha} |")
    return "\n".join(lines)
