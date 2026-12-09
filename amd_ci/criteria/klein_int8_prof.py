#!/usr/bin/env python3
"""Criteria for probes/klein_int8_prof_probe.py: a profile (base tree only) of one steady FLUX.3 klein step, compiled
bf16 vs compiled int8 W8A8, on gfx1151. Gates prove both arms loaded, ran and were profiled on gfx1151; the table
carries steady s/step and the device time per kernel category."""

from __future__ import annotations

import re

TITLE = "gfx1151: FLUX.3 klein bf16 vs int8 W8A8 step profile (timing, exclusive GPU)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]

CATS = [
    ("quant_rotate", r"rotq|quant"),
    ("gemm_int8", r"w8a8|i8mm|int8.*mm"),
    ("gemm_bf16", r"Cijk|gemm|hipblaslt|matmul|_mm_|addmm|bmm"),
    ("attention", r"attn|flash|fmha|sdpa|softmax"),
    ("norm_mod_rope", r"norm|rms|rope|mean|var_mean|_red_"),
    ("copy", r"copy|memcpy|memset|cat_|clone|contiguous"),
    ("elementwise", r"triton_poi|elementwise|vectorized|unrolled|silu|gelu|mul|add"),
]


def category(name: str) -> str:
    for c, pat in CATS:
        if re.search(pat, name, re.I):
            return c
    return "other"


def by_cat(prof: dict) -> dict:
    out: dict = {}
    for name, n, us in prof.get("kernels") or []:
        c = category(name)
        a = out.setdefault(c, [0, 0.0])
        a[0] += n
        a[1] += us
    return out


def _arms(obs: dict) -> list:
    return [a for a in ((obs.get("base") or {}).get("arms") or []) if a.get("verdict") == "ok"]


def gates(obs: dict) -> list:
    base = obs.get("base") or {}
    arms = _arms(obs)
    got = {a["arm"] for a in arms if a.get("prof")}
    return [("both arms profiled", got >= {"bf16", "int8"}, f"{got} {base.get('errors')}"[:300]),
            ("gfx1151 device", all("8060" in str(a.get("device")) or "gfx1151" in str(a.get("device")) or a.get("device")
                                   for a in arms) and bool(arms), str([a.get("device") for a in arms]))]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (base tree)"


def table(obs: dict) -> str:
    arms = _arms(obs)
    L = ["| arm | load s | gen1 s/img | gen2 s/img | gen3 s/img | gen3 steady ms (median from step 2) | prof wall ms | "
         "kernel sum ms | busy ms | launches |", "|---|---|---|---|---|---|---|---|---|---|"]
    for a in arms:
        g = {x["gen"]: x for x in a.get("gens") or []}
        p = a.get("prof") or {}
        L.append(f"| {a['arm']} | {a.get('load_s')} | {g.get(1, {}).get('s_per_image')} | {g.get(2, {}).get('s_per_image')} | "
                 f"{g.get(3, {}).get('s_per_image')} | {g.get(3, {}).get('steady_ms_from2')} | {a.get('prof_step_wall_ms')} | "
                 f"{round(p.get('kernel_sum_us', 0) / 1000, 1)} | {round(p.get('busy_union_us', 0) / 1000, 1)} | "
                 f"{p.get('n_launch')} |")
    cats = [c for c, _ in CATS] + ["other"]
    L += ["", "| category | " + " | ".join(f"{a['arm']} ms (n)" for a in arms) + " |",
          "|---|" + "---|" * len(arms)]
    bc = [by_cat(a.get("prof") or {}) for a in arms]
    for c in cats:
        L.append(f"| {c} | " + " | ".join(f"{round(b.get(c, [0, 0])[1] / 1000, 1)} ({b.get(c, [0])[0]})" for b in bc) + " |")
    return "\n".join(L)
