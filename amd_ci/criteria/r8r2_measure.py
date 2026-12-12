#!/usr/bin/env python3
"""Criteria for probes/r8r2_probe.py (codex r8 round 2). Measurement only: the gates prove both states ran on gfx1151
and produced every planned observation; KEEP / KILL is read from the table (hash, peak, time per state)."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: r8-002-3 LTX per-tap edge frames (Windows) / r8-002-5 Qwen bounded INT8 single concat"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows", "exclusive_gpu", "nvidia", "multi_gpu"]


def _ltx_ok(o):
    return [r for r in o.get("ltx") or [] if r.get("rc") == 0 and len(r.get("runs") or []) == 2]


def gates(obs: dict) -> list:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} gfx1151", str(o.get("arch") or "").startswith("gfx1151"), str(o.get("arch"))))
        parts = str(o.get("parts") or "").split(",")
        if "qwen" in parts:
            q = o.get("qwen") or {}
            out.append((f"{name} qwen observed", q.get("rc") == 0 and "math_only" in q, str(q.get("error") or q.get("rc"))))
        if "ltx" in parts:
            out.append((f"{name} ltx 3 reps", len(_ltx_ok(o)) >= 3, str(len(_ltx_ok(o)))))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only; read the table"


def table(obs: dict) -> str:
    L = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        L.append(f"## {name}: torch {o.get('torch')} hip {o.get('hip')} {o.get('gpu')} {o.get('arch')}")
        q = o.get("qwen")
        if q:
            L.append(f"qwen: kernels {q.get('kernels')} math_only {q.get('math_only')} cat {q.get('cat_ms_median')} ms "
                     f"{q.get('cat_ms_all')} bytes {q.get('cat_bytes')} err {q.get('error')}")
        s = o.get("ltx_smoke")
        if s:
            L.append(f"smoke rc={s.get('rc')} runs {s.get('runs')} err {s.get('error')} {str(s.get('tail') or '')[-600:]}")
        for r in o.get("ltx") or []:
            L.append(f"{r.get('tag')} rc={r.get('rc')} diffusers {r.get('diffusers')} installed {r.get('pertap_installed')} "
                     f"runs {r.get('runs')} err {r.get('error')} {str(r.get('tail') or '')[-600:]}")
        ok = _ltx_ok(o)
        if ok:
            for i, lab in ((0, "first"), (1, "warm")):
                ts = [r["runs"][i]["s"] for r in ok]
                pk = [r["runs"][i]["peak_alloc"] / 2**30 for r in ok]
                L.append(f"{name} {lab}: s median {st.median(ts):.3f} {ts}; peak GiB median {st.median(pk):.3f} "
                         f"{[round(p, 3) for p in pk]}; sha {sorted({r['runs'][i]['sha'][:16] for r in ok})}")
    return "\n".join(L)
