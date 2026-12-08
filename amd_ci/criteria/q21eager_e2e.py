#!/usr/bin/env python3
"""Criteria for probes/q21eager_probe.py: the Qwen-Image-2.1 eager fused step on eager loads (Turbo, 1024^2).

Regression mode: the head may not render the bf16 eager load slower than base (H vs B beyond the B spread) and its
tests must pass. Gates: both pytest runs collected, every timed arm rendered, the head arms ran the kernel
(qk_fused > 0) and the base / kill-switch arms did not (qk_fused == 0). The table carries the s/step of every arm,
the gain of H over B and K, LPIPS / PSNR of each pair, and the kernel micro check."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: Qwen-Image-2.1-Turbo eager fused q/k RMSNorm + RoPE on eager loads (Studio, exclusive GPU)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu"]
STEPS_DEFAULT = 8
SIDES = ("B", "H", "K", "BI", "HI", "KI", "BP", "HP")


def _arms(head: dict) -> dict:
    return head.get("arms") or {}


def _steps(rec: dict) -> int:
    p = rec.get("params") or {}
    return int(p.get("steps") or p.get("num_inference_steps") or STEPS_DEFAULT)


def _per_step(rec: dict) -> list:
    return [r["denoise_s"] / _steps(rec) for r in rec.get("renders") or [] if r.get("denoise_s")]


def _side(head: dict, side: str) -> list:
    vals = []
    for rec in _arms(head).values():
        if rec.get("side") == side and rec.get("verdict") == "ok":
            ps = _per_step(rec)
            if ps:
                vals.append(statistics.median(ps))
    return vals


def _walls(head: dict, side: str) -> list:
    vals = []
    for rec in _arms(head).values():
        if rec.get("side") == side and rec.get("verdict") == "ok":
            w = [r["wall_s"] for r in rec.get("renders") or [] if r.get("wall_s")]
            if w:
                vals.append(statistics.median(w))
    return vals


def _fused(rec: dict) -> int:
    return sum(int((r.get("q21") or {}).get("qk_fused") or 0) for r in rec.get("renders") or [])


def _bcast(rec: dict) -> int:
    return sum(int((r.get("q21") or {}).get("mod_broadcast") or 0) for r in rec.get("renders") or [])


def _pair(head: dict, a: str, b: str) -> dict:
    for p in ((head.get("scores") or {}).get("pairs") or []):
        if p.get("a") == f"q21_{a}" and p.get("b") == f"q21_{b}":
            return p
    return {}


def _identical(p: dict) -> bool:
    return bool(p.get("rows")) and all(r.get("identical") for r in p["rows"])


def _timed(head: dict) -> dict:
    return {t: r for t, r in _arms(head).items() if r.get("side") not in (None, "W")}


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    timed = _timed(head)
    bad = [t for t, r in timed.items() if r.get("verdict") != "ok" or not _per_step(r)]
    dense_bad = [t for t in bad if r_side(timed[t]) in ("B", "H", "K")]
    head_arms = {t: r for t, r in timed.items() if r.get("side") in ("H", "HI", "HP") and r.get("verdict") == "ok"}
    off_arms = {t: r for t, r in timed.items()
                if r.get("side") in ("B", "K", "BI", "KI", "BP") and r.get("verdict") == "ok"}
    not_engaged = [t for t, r in head_arms.items() if _fused(r) <= 0]
    leaked = [t for t, r in off_arms.items() if _fused(r) or _bcast(r)]
    return [("base pytest collected", bool((base.get("pytest") or {}).get("cases")),
             str((base.get("pytest") or {}).get("rc"))),
            ("head pytest collected", bool((head.get("pytest") or {}).get("cases")),
             str((head.get("pytest") or {}).get("rc"))),
            ("bf16 timed arms rendered", bool(timed) and not dense_bad, f"{len(timed)} arms, failed {bad}"),
            ("head arms ran the fused kernel", bool(head_arms) and not not_engaged, f"not engaged: {not_engaged}"),
            ("base / kill-switch arms stayed stock", not leaked, f"engaged: {leaked}")]


def r_side(rec: dict) -> str:
    return str(rec.get("side"))


def head_is_worse(base: dict, head: dict) -> tuple:
    hp = head.get("pytest") or {}
    failed = sorted(k for k, v in (hp.get("cases") or {}).items() if v == "failed")
    if failed:
        return True, f"head tests failed: {failed[:5]}"
    b, h = _side(head, "B"), _side(head, "H")
    if not b or not h:
        return False, "no B / H timing"
    spread = (max(b) - min(b)) if len(b) > 1 else 0.0
    bm, hm = statistics.median(b), statistics.median(h)
    if hm > bm + max(spread, 0.01 * bm):
        return True, f"head bf16 eager {hm:.3f} s/step vs base {bm:.3f} (spread {spread:.3f})"
    return False, f"H {hm:.3f} vs B {bm:.3f} s/step ({(hm / bm - 1) * 100:+.1f}%)"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    L = [f"torch {head.get('torch')} hip {head.get('hip')} triton {head.get('triton')} arch {head.get('arch')} "
         f"platform {head.get('platform')} mode {head.get('mode')}", "",
         "| arm | s/step per round (median of renders) | median s/step | s/image | vs base | vs kill switch | "
         "qk_fused / render | LPIPS vs B1 |", "|---|---|---|---|---|---|---|---|"]
    vs = {p["a"]: p for p in ((head.get("scores") or {}).get("vs_ref") or [])}
    for side in SIDES:
        v = _side(head, side)
        if not v:
            continue
        med = statistics.median(v)
        ref_b = _side(head, {"I": "BI", "P": "BP"}.get(side[-1], "B") if len(side) > 1 else "B")
        ref_k = _side(head, "KI" if side.endswith("I") else ("" if side.endswith("P") else "K"))
        rel_b = f"{(med / statistics.median(ref_b) - 1) * 100:+.2f}%" if ref_b else ""
        rel_k = f"{(med / statistics.median(ref_k) - 1) * 100:+.2f}%" if ref_k else ""
        w = _walls(head, side)
        recs = [r for r in _timed(head).values() if r.get("side") == side and r.get("verdict") == "ok"]
        fused = sorted({_fused(r) // max(1, len(r.get("renders") or [])) for r in recs})
        lp = (vs.get(f"q21_{side}1") or {}).get("lpips_mean")
        L.append(f"| {side} | {', '.join(f'{x:.3f}' for x in v)} | {med:.3f} | "
                 f"{statistics.median(w) if w else ''} | {rel_b} | {rel_k} | {fused} | {lp} |")
    L += ["", "| pair | identical | LPIPS mean | LPIPS max | PSNR |", "|---|---|---|---|---|"]
    for p in ((head.get("scores") or {}).get("pairs") or []):
        L.append(f"| {p['a'][4:]} vs {p['b'][4:]} | {_identical(p)} | {p.get('lpips_mean')} | {p.get('lpips_max')} | "
                 f"{p.get('psnr_mean')} |")
    m = head.get("micro") or {}
    L += ["", f"Kernel micro ({m.get('shape')} {m.get('dtype')}, fusion {m.get('fusion')}, verdict {m.get('verdict')}"
              f" {m.get('error') or ''}):", ""]
    for c in m.get("cases") or []:
        L.append(f"- scale {c.get('scale')}: kernel==stock {c.get('kernel_eq_stock')} "
                 f"(mismatch {c.get('kernel_vs_stock_mismatch_frac')}), tier==stock {c.get('tier_eq_stock')}; "
                 f"mean abs err vs fp64 stock {c.get('stock_mean_abs_err'):.3e} tier {c.get('tier_mean_abs_err'):.3e} "
                 f"kernel {c.get('kernel_mean_abs_err'):.3e}; ms stock {c.get('stock_ms')} tier {c.get('tier_ms')} "
                 f"kernel {c.get('kernel_ms')}")
    L += ["", "Load lines (round 1):", ""]
    for side in SIDES:
        rec = _arms(head).get(f"{side}1") or {}
        if rec:
            L.append(f"- {side}1 q21_eager {rec.get('q21_eager')} speed {(rec.get('status') or {}).get('speed_mode')} "
                     f"quant {(rec.get('status') or {}).get('transformer_quant')} err {rec.get('error')}")
    return "\n".join(L)
