#!/usr/bin/env python3
"""Criteria for probes/gk_tile_bench_probe.py: a measurement (base tree only) of RDNA W8A8 int8 GEMM tiles at FLUX.3
klein 1024^2 shapes on gfx1151. Gates prove the sweep ran on gfx1151 with today's tile equal to the fp64 oracle; the
table carries per-shape today / best bit-identical tile / bf16 F.linear and the per-step projection."""

from __future__ import annotations

TITLE = "gfx1151: RDNA W8A8 int8 GEMM tile sweep at FLUX.3 klein shapes (timing, exclusive GPU)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]


def gates(obs: dict) -> list:
    base = obs.get("base") or {}
    rows = base.get("rows") or []
    return [("base measured", base.get("verdict") == "ok", str(base.get("error") or base.get("verdict"))[:300]),
            ("gfx1151", base.get("arch") == "gfx1151", str(base.get("arch"))),
            ("race off", base.get("race_mode") == "off", str(base.get("race_mode"))),
            ("today == fp64 oracle", bool(rows) and all(r.get("today_vs_oracle_equal") for r in rows),
             str([r.get("today_vs_oracle_equal") for r in rows]))]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (base tree)"


def table(obs: dict) -> str:
    b = obs.get("base") or {}
    L = [f"torch {b.get('torch')} triton {b.get('triton')} arch {b.get('arch')} table {b.get('gemm_table')}",
         f"per-step GEMM ms (calls x ms): {b.get('per_step_gemm_ms')}", "",
         "| M x N x K | calls | today tile | today ms | best tile | best ms | best/today | bf16 ms | not equal |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in b.get("rows") or []:
        ratio = round(r["best_ms"] / r["today_ms"], 3) if r.get("today_ms") else None
        L.append(f"| {r['m']} x {r['n']} x {r['k']} | {r['calls']} | {r['today']} | {r['today_ms']} | {r['best']} | "
                 f"{r['best_ms']} | {ratio} | {r.get('bf16_ms')} | {len(r.get('not_equal') or [])} |")
    return "\n".join(L)
