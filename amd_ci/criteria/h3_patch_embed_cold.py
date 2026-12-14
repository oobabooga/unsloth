#!/usr/bin/env python3
"""Criteria for probes/h3_patch_embed_probe.py: on a cold MIOpen cache the base's H3-Image vision patch embed
(stock Conv3d) stalls or fails at 16384 patches; the head's runs as a matmul, fast and as accurate."""

from __future__ import annotations

import math

TITLE = "MiniMax-H3-Image vision patch embed, cold MIOpen cache, 16384 patches (gfx1151), base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
SLOW_S = 10.0
FAST_S = 5.0
REL_TOL = 2e-2


def _runs(o: dict) -> list:
    return list((o or {}).get("runs") or [])


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in obs.items():
        if name.startswith("_") or not isinstance(o, dict):
            continue
        runs = _runs(o)
        out.append((f"{name}: probe ran", bool(runs) and o.get("_probe_rc") in (None, 0), f"{len(runs)} runs"))
        envs = [r for r in runs if r.get("hip") and "gfx1151" in str(r.get("arch"))]
        out.append((f"{name}: ROCm torch on gfx1151", len(envs) == len(runs) and bool(runs),
                    str([(r.get("hip"), r.get("arch")) for r in runs])))
    return out


def table(obs: dict) -> str:
    rows = ["| state | run | patched | first call s | second call s | rel err vs fp32 | process s | error |",
            "|---|---|---|---|---|---|---|---|"]
    for name, o in obs.items():
        if name.startswith("_") or not isinstance(o, dict):
            continue
        for i, r in enumerate(_runs(o)):
            f = lambda k: f"{r[k]:.3f}" if isinstance(r.get(k), (int, float)) else "-"
            rows.append(f"| {name} | {i} | {r.get('patched')} | {f('first_call_s')} | {f('second_call_s')} | "
                        f"{r.get('rel_err_vs_fp32', '-')} | {f('process_s')} | {str(r.get('error') or '')[:120]} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> tuple[bool, str]:
    runs = _runs(base)
    bad = [r for r in runs if r.get("error") or (r.get("first_call_s") or 0) >= SLOW_S]
    ok = bool(runs) and len(bad) == len(runs) and not any(r.get("patched") for r in runs)
    return ok, f"{len(bad)}/{len(runs)} base runs stalled >= {SLOW_S} s or failed on the first call"


def head_is_fixed(head: dict) -> tuple[bool, str]:
    runs = _runs(head)
    probs = []
    for i, r in enumerate(runs):
        if r.get("error"):
            probs.append(f"run {i} error {r['error'][:120]}")
            continue
        if not r.get("patched"):
            probs.append(f"run {i} not patched")
        if not (r.get("first_call_s") or 1e9) < FAST_S:
            probs.append(f"run {i} first call {r.get('first_call_s')} s")
        e = r.get("rel_err_vs_fp32")
        if not (isinstance(e, float) and math.isfinite(e) and e <= REL_TOL and r.get("finite")):
            probs.append(f"run {i} rel err {e}")
    if not runs:
        probs.append("no runs")
    return not probs, "; ".join(probs) or f"every head run patched, first call < {FAST_S} s, rel err <= {REL_TOL}"
