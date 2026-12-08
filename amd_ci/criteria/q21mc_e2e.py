#!/usr/bin/env python3
"""Criteria for probes/q21mc_probe.py: Qwen-Image-2.1-Turbo chunked ROCm attention (1536 / 2048 px) and bounded math
attention (1024 px, SDPA math only) running the active QKV prologue, the eager fused q/k RMSNorm + RoPE step.

Regression mode: the head may not render any cell slower than base (H vs B beyond the B spread) and its tests must
pass. Gates: both pytest runs collected, every timed arm rendered, Studio's processor ran in every arm (chunked /
bounded path count > 0), the head arms ran the kernel (qk_fused > 0) and the base / kill-switch arms did not."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: Qwen-Image-2.1-Turbo chunked and math attention run the eager fused q/k step (exclusive GPU)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu"]
STEPS_DEFAULT = 8
SIDES = ("B", "H", "K")
PATH = {"c1536": "chunked", "c2048": "chunked", "c1536p": "chunked", "m1024": "bounded", "m1024n": "bounded"}


def _arms(head: dict) -> dict:
    return head.get("arms") or {}


def _timed(head: dict) -> dict:
    return {t: r for t, r in _arms(head).items() if r.get("side") in SIDES}


def _steps(rec: dict) -> int:
    p = rec.get("params") or {}
    return int(p.get("steps") or p.get("num_inference_steps") or STEPS_DEFAULT)


def _per_step(rec: dict) -> list:
    return [r["denoise_s"] / _steps(rec) for r in rec.get("renders") or [] if r.get("denoise_s")]


def _ok(head: dict, cell: str, side: str) -> list:
    return [r for r in _timed(head).values()
            if r.get("cell") == cell and r.get("side") == side and r.get("verdict") == "ok"]


def _side(head: dict, cell: str, side: str) -> list:
    return [statistics.median(_per_step(r)) for r in _ok(head, cell, side) if _per_step(r)]


def _count(rec: dict, key: str) -> list:
    if key == "qk_fused":
        return [int((r.get("q21") or {}).get("qk_fused") or 0) for r in rec.get("renders") or []]
    return [int((r.get("paths") or {}).get(key) or 0) for r in rec.get("renders") or []]


def _pair(head: dict, cell: str, a: str, b: str) -> dict:
    for p in (((head.get("scores") or {}).get(cell) or {}).get("pairs") or []):
        if p.get("a") == f"{cell}_{a}" and p.get("b") == f"{cell}_{b}":
            return p
    return {}


def _identical(p: dict) -> bool:
    return bool(p.get("rows")) and all(r.get("identical") for r in p["rows"])


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    timed = _timed(head)
    bad = [t for t, r in timed.items() if r.get("verdict") != "ok" or not _per_step(r)]
    no_path = [t for t, r in timed.items() if r.get("verdict") == "ok"
               and min(_count(r, PATH.get(r.get("cell"), "chunked")) or [0]) <= 0]
    heads = {t: r for t, r in timed.items() if r.get("side") == "H" and r.get("verdict") == "ok"}
    offs = {t: r for t, r in timed.items() if r.get("side") in ("B", "K") and r.get("verdict") == "ok"}
    # base: stock fallbacks (the segmented prefill on the chunked path) may still run it; never inside the path
    not_engaged = [t for t, r in heads.items() if min(_count(r, "qk_path") or [0]) <= 0]
    leaked = [t for t, r in offs.items() if any(_count(r, "qk_path"))
              or (r.get("side") == "K" and any(_count(r, "qk_fused")))]
    return [("base pytest collected", bool((base.get("pytest") or {}).get("cases")),
             str((base.get("pytest") or {}).get("rc"))),
            ("head pytest collected", bool((head.get("pytest") or {}).get("cases")),
             str((head.get("pytest") or {}).get("rc"))),
            ("timed arms rendered", bool(timed) and not bad, f"{len(timed)} arms, failed {bad}"),
            ("Studio chunked / bounded processor ran in every arm", bool(timed) and not no_path,
             f"path not taken: {no_path}"),
            ("head arms ran the fused kernel inside the path", bool(heads) and not not_engaged, f"not engaged: {not_engaged}"),
            ("base path / kill-switch arms stayed stock", not leaked, f"engaged: {leaked}")]


def head_is_worse(base: dict, head: dict) -> tuple:
    hp = head.get("pytest") or {}
    failed = sorted(k for k, v in (hp.get("cases") or {}).items() if v == "failed")
    if failed:
        return True, f"head tests failed: {failed[:5]}"
    msgs, worse = [], False
    for cell in head.get("cells") or ():
        b, h = _side(head, cell, "B"), _side(head, cell, "H")
        if not b or not h:
            msgs.append(f"{cell}: no B / H timing")
            continue
        spread = (max(b) - min(b)) if len(b) > 1 else 0.0
        bm, hm = statistics.median(b), statistics.median(h)
        if hm > bm + max(spread, 0.01 * bm):
            worse = True
        msgs.append(f"{cell} H {hm:.3f} vs B {bm:.3f} s/step ({(hm / bm - 1) * 100:+.1f}%, B spread {spread:.3f})")
    return worse, "; ".join(msgs)


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    L = [f"torch {head.get('torch')} hip {head.get('hip')} triton {head.get('triton')} arch {head.get('arch')} "
         f"platform {head.get('platform')}", "",
         "| cell | arm | s/step per round | median s/step | vs base | vs kill | qk_fused / render | in path / render "
         "| path calls / render | processors | LPIPS vs B1 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for cell in head.get("cells") or ():
        vs = {p["a"]: p for p in (((head.get("scores") or {}).get(cell) or {}).get("vs_ref") or [])}
        b, k = _side(head, cell, "B"), _side(head, cell, "K")
        for side in SIDES:
            v = _side(head, cell, side)
            if not v:
                continue
            med = statistics.median(v)
            recs = _ok(head, cell, side)
            fused = sorted({c for r in recs for c in _count(r, "qk_fused")})
            inpath = sorted({c for r in recs for c in _count(r, "qk_path")})
            path = sorted({c for r in recs for c in _count(r, PATH.get(cell, "chunked"))})
            procs = (recs[0].get("processors") if recs else None)
            lp = (vs.get(f"{cell}_{side}1") or {}).get("lpips_mean")
            rb = f"{(med / statistics.median(b) - 1) * 100:+.2f}%" if b else ""
            rk = f"{(med / statistics.median(k) - 1) * 100:+.2f}%" if k else ""
            L.append(f"| {cell} | {side} | {', '.join(f'{x:.3f}' for x in v)} | {med:.3f} | {rb} | {rk} | {fused} | {inpath} | "
                     f"{path} | {procs} | {lp} |")
    L += ["", "| pair | identical | LPIPS mean | LPIPS max | PSNR |", "|---|---|---|---|---|"]
    for cell in head.get("cells") or ():
        for p in (((head.get("scores") or {}).get(cell) or {}).get("pairs") or []):
            L.append(f"| {p['a']} vs {p['b']} | {_identical(p)} | {p.get('lpips_mean')} | {p.get('lpips_max')} | "
                     f"{p.get('psnr_mean')} |")
    L += ["", "Load lines (round 1):", ""]
    for t, rec in sorted(_timed(head).items()):
        if rec.get("round") == 1:
            L.append(f"- {t} q21_eager {rec.get('q21_eager')} math_only {rec.get('math_only_forced')} "
                     f"speed {(rec.get('status') or {}).get('speed_mode')} err {rec.get('error')}")
    return "\n".join(L)
