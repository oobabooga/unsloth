#!/usr/bin/env python3
"""Criteria for probes/q21i8_probe.py (diagnostic): Qwen-Image-2.1-Turbo with Studio's INT8 attention, the eager
fused q/k step on (main), off (kill switch) and on with the rounding fix (head), each scored against an fp32-attention
reference render on the same GPU. Gates prove each arm ran what it claims; the table carries the numbers."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: Qwen-Image-2.1 eager q/k step vs an fp32 attention reference, INT8 attention on / off"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "nvidia", "multi_gpu"]
STEP_ON = ("A1", "A2", "F1", "DN1", "FN1")
STEP_OFF = ("R1", "B1", "B2", "DF1")
I8_ON = ("A1", "A2", "B1", "B2", "F1")
I8_OFF = ("R1", "DN1", "DF1", "FN1")


def _arms(head: dict) -> dict:
    return head.get("arms") or {}


def _sum(rec: dict, key: str) -> list:
    out = []
    for r in rec.get("renders") or []:
        if key == "qk_fused":
            out.append(int((r.get("q21") or {}).get("qk_fused") or 0))
        else:
            out.append(int(r.get(key) or 0))
    return out


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    arms = _arms(head)
    want = len(head.get("cells") or []) * len(head.get("sides") or [])
    bad = [t for t, r in arms.items() if r.get("verdict") != "ok" or len(r.get("renders") or []) < 6]
    i8_missing = [t for t, r in arms.items() if r.get("side") in I8_ON and min(_sum(r, "int8_calls") or [0]) <= 0]
    i8_leak = [t for t, r in arms.items() if r.get("side") in I8_OFF and any(_sum(r, "int8_calls"))]
    step_missing = [t for t, r in arms.items() if r.get("side") in STEP_ON and min(_sum(r, "qk_fused") or [0]) <= 0]
    step_leak = [t for t, r in arms.items() if r.get("side") in STEP_OFF and any(_sum(r, "qk_fused"))]
    ref_missing = [t for t, r in arms.items() if r.get("side") == "R1" and min(_sum(r, "ref_calls") or [0]) <= 0]
    kb, kh = base.get("kcheck") or {}, head.get("kcheck") or {}
    return [
        ("base pytest collected", bool((base.get("pytest") or {}).get("cases")), str((base.get("pytest") or {}).get("rc"))),
        ("head pytest collected", bool((head.get("pytest") or {}).get("cases")), str((head.get("pytest") or {}).get("rc"))),
        ("every arm rendered 6 images", len(arms) == want and not bad, f"{len(arms)} of {want} arms, failed {bad}"),
        ("INT8 attention ran in every INT8 arm", not i8_missing, f"missing: {i8_missing}"),
        ("INT8 attention never ran in the INT8-off arms", not i8_leak, f"leaked: {i8_leak}"),
        ("fused q/k step ran in every step-on arm", not step_missing, f"missing: {step_missing}"),
        ("fused q/k step never ran in the kill-switch / reference arms", not step_leak, f"leaked: {step_leak}"),
        ("fp32 reference processor ran in the reference arms", not ref_missing, f"missing: {ref_missing}"),
        ("kernel check ran in both trees", bool(kb.get("ok")) and bool(kh.get("ok")),
         f"base {kb.get('error')} head {kh.get('error')}"),
    ]


def head_is_worse(base: dict, head: dict) -> tuple:
    hp = head.get("pytest") or {}
    failed = sorted(k for k, v in (hp.get("cases") or {}).items() if v == "failed")
    if failed:
        return True, f"head tests failed: {failed[:5]}"
    return False, "diagnostic: see the table"


def _per_step(rec: dict) -> list:
    steps = int((rec.get("params") or {}).get("steps") or 8)
    return [r["denoise_s"] / steps for r in (rec.get("renders") or [])[1:] if r.get("denoise_s")]


def table(obs: dict) -> str:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    L = [f"torch {head.get('torch')} hip {head.get('hip')} triton {head.get('triton')} arch {head.get('arch')} "
         f"platform {head.get('platform')}", ""]
    for name, st in (("base", base), ("head", head)):
        k = st.get("kcheck") or {}
        for norm in ("stock_norm", "eager_tier_norm"):
            row = k.get(norm) or {}
            L.append(f"- kcheck {name} {norm}: kernel ran {row.get('kernel_ran')}, kernel vs pair mismatched "
                     f"{row.get('kernel_vs_pair_mismatch')} / {row.get('elements')}, kernel err {row.get('kernel_err')}, "
                     f"pair err {row.get('pair_err')}")
    L += ["", "| cell | arm | tree | LPIPS vs R1 mean | LPIPS max | PSNR vs R1 | per-prompt LPIPS | int8 / render | "
          "qk_fused / render | median s/step (renders 2-6) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for cell in head.get("cells") or ():
        sc = (head.get("scores") or {}).get(cell) or {}
        vs = {p["a"]: p for p in sc.get("vs_ref") or []}
        for tag, rec in sorted(_arms(head).items()):
            if rec.get("cell") != cell:
                continue
            p = vs.get(tag) or {}
            per = [r.get("lpips") for r in p.get("rows") or []]
            ps = _per_step(rec)
            L.append(f"| {cell} | {rec.get('side')} | {rec.get('tree')} | {p.get('lpips_mean')} | {p.get('lpips_max')} | "
                     f"{p.get('psnr_mean')} | {per} | {sorted(set(_sum(rec, 'int8_calls')))} | "
                     f"{sorted(set(_sum(rec, 'qk_fused')))} | {round(statistics.median(ps), 3) if ps else None} |")
        L += ["", "| pair | identical | LPIPS mean | LPIPS max | PSNR | per-prompt LPIPS |", "|---|---|---|---|---|---|"]
        for p in sc.get("pairs") or []:
            same = bool(p.get("rows")) and all(r.get("identical") for r in p["rows"])
            L.append(f"| {p['a']} vs {p['b']} | {same} | {p.get('lpips_mean')} | {p.get('lpips_max')} | "
                     f"{p.get('psnr_mean')} | {[r.get('lpips') for r in p.get('rows') or []]} |")
        L.append("")
    return "\n".join(L)
