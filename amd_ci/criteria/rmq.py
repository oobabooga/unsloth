#!/usr/bin/env python3
"""Criteria (diagnostic): RDNA merged projection GEMMs on gfx1151 (probes/rmq_probe.py). Judged by hand from the
observations (timing needs the A/A spread and the ABBA pass); the gates only check every planned arm rendered."""

from __future__ import annotations

TITLE = "gfx1151: native RDNA W8A8 merged projection GEMMs (H3 fused to_qkv, Krea-2 qkvg + gate/up, Klein qkv + mlp)"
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
    lines = ["| state | order | task | arm | rc | load s | first s | warm wall s | step ms med | rotq/mm | sha |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        for r in (obs.get(s) or {}).get("runs") or []:
            d = r.get("data") or {}
            rs = d.get("renders") or []
            first = rs[0] if rs else {}
            warm = rs[1:]
            lines.append(
                f"| {s} | {r.get('order')} | {r.get('task')} | {r.get('arm')} | {r.get('rc')} | {d.get('load_s')} "
                f"| {first.get('wall_s')} | {[x.get('wall_s') for x in warm]} "
                f"| {[x.get('step_ms_median') for x in warm]} | {first.get('rdna_calls')} | {first.get('sha')} |")
    return "\n".join(lines)
