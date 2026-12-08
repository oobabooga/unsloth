#!/usr/bin/env python3
"""Criteria for probes/fp8_block_route_probe.py: base runs the emulated fp8 block GEMM and stalls (timeout, or a
call over SLOW_S); head takes dequant + 16-bit matmul at every row count, fast, matching the reference."""

from __future__ import annotations

TITLE = "Block FP8 forward + backward on gfx1151: route and seconds per new row count, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
SLOW_S = 60.0
FAST_S = 30.0
TOL = 2e-2


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _calls(o):
    return (o.get("route") or {}).get("calls") or []


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        r = o.get("route") or {}
        out.append((f"{name}: ROCm torch on a gfx arch", bool(r.get("hip")) and "gfx" in str(r.get("arch")),
                    f"{r.get('arch')} hip={r.get('hip')} triton={r.get('triton')}"))
        out.append((f"{name}: probe reached the first FP8 call", "block_matmul" in r,
                    str(r.get("error") or r.get("block_matmul"))))
    return out


def table(obs):
    rows = ["| state | arch / triton | block GEMM | per M: route, seconds, rel err | timed out | pytest |",
            "|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        r = o.get("route") or {}
        cells = "; ".join(
            f"M={c['M']}: {'gemm' if c['gemm'] else 'dequant'} {c['seconds']:.2f}s err {c['rel_err']:.1e}/{c['grad_rel_err']:.1e}"
            for c in _calls(o)) or "none finished"
        rows.append(f"| {name} | {r.get('arch')} / {r.get('triton')} | {r.get('block_matmul')} | {cells} | "
                    f"{o.get('route_timed_out')} ({o.get('route_wall_s', 0):.0f}s) | {o.get('pytest_rc')} |")
    return "\n".join(rows)


def base_shows_defect(base):
    calls = _calls(base)
    stalled = base.get("route_timed_out") or any(c["seconds"] > SLOW_S for c in calls)
    took_gemm = any(c["gemm"] for c in calls) or (base.get("route_timed_out") and len(calls) < 4)
    return bool(stalled and took_gemm)


def head_is_fixed(head):
    calls = _calls(head)
    return (
        len(calls) == 4
        and not head.get("route_timed_out")
        and all(c["gemm"] == 0 and c["dequant"] >= 1 for c in calls)
        and all(c["rel_err"] < TOL and c["grad_rel_err"] < TOL for c in calls)
        and sum(c["seconds"] for c in calls) < FAST_S
        and head.get("pytest_rc") == 0
    )
