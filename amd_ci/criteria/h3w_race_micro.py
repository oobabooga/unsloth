#!/usr/bin/env python3
"""Criteria (DIAGNOSTIC): MiniMax-H3 video attention microbench on gfx1151 Windows (judges
probes/h3w_race_micro_probe.py). Reports native SDPA vs long Triton INT8 at 15431 rows, per fresh process. The ship
decision (INT8 >15% and >= 40 ms faster per call, finite and repeatable) is made from the table, not here."""

from __future__ import annotations

import statistics

TITLE = "gfx1151 Windows: H3 video attention, native SDPA vs long Triton INT8 at 15431 rows (diagnostic)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows", "windows_rocm_wddm", "exclusive_gpu", "nvidia", "discrete_gpu", "linux"]


def _runs(obs):
    return [(n, i, r) for n, v in obs.items() if not n.startswith("_") for i, r in enumerate((v or {}).get("runs") or [])]


def gates(obs):
    runs = _runs(obs)
    out = [("every child process produced timings", bool(runs) and all(
        not r.get("error") and r.get("bench_ms") for _, _, r in runs),
        "; ".join(f"{n}{i}: {r.get('error')}" for n, i, r in runs if r.get("error")))]
    out.append(("Windows ROCm gfx1151", all(r.get("platform") == "win32" and r.get("arch") == "gfx1151"
                                            and r.get("hip") for _, _, r in runs),
                str({f"{n}{i}": (r.get("platform"), r.get("arch"), r.get("hip")) for n, i, r in runs})))
    out.append(("Studio code from each checkout", all(r.get("from_checkout") for _, _, r in runs), ""))
    return out


def table(obs):
    rows = ["| state | proc | torch / triton | check ok / long ok | check s | race ms (3x) | bench native med | "
            "bench int8 med | gain | finite / repeat | native ops | host avail GB |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, i, r in _runs(obs):
        b = r.get("bench_ms") or {}
        nm = statistics.median(b["native"]) if b.get("native") else float("nan")
        im = statistics.median(b["int8"]) if b.get("int8") else float("nan")
        c = r.get("check") or {}
        rows.append(f"| {n} | {i} | {r.get('torch')} / {r.get('triton')} | {c.get('ok')} / {c.get('long_ok')} | "
                    f"{r.get('check_s')} | {r.get('race_ms')} | {nm:.1f} | {im:.1f} | {1 - im / nm:.3f} | "
                    f"{r.get('int8_finite')} / {r.get('int8_repeat_equal')} | {r.get('native_ops')} | "
                    f"{(r.get('host_mem_start') or {}).get('available_gb')} | ")
        if r.get("error"):
            rows.append(f"| {n} | {i} | ERROR {r.get('error')} |" + " |" * 9)
    return "\n".join(rows)


def head_is_worse(base, head):
    return False, "diagnostic microbench, judged from the table"
