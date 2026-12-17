#!/usr/bin/env python3
"""Criteria (diagnostic): AMD6 cells per state, judged by hand from the observations.

Tabled: per cell, finished or error, losses, step time, peak memory, bf16 answers, Muon digests, SSM kernel route.
Regression flags (head worse) are computed but the run is DIAGNOSTIC: the per-state observations are the evidence.
Gates: each state's cells imported that state's unsloth / unsloth_zoo and ran on a HIP device.
"""
from __future__ import annotations

import os

TITLE = "AMD6: day sweep 2026-12-17 (core 25f1163585 + zoo f0163b1d03 vs core 12971f1a97 + zoo 97b6ef7126)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu"]


def _norm(p):
    return os.path.normcase(os.path.normpath(str(p or "")))


def _cells(o):
    return (o or {}).get("cells") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck, zd = _norm(o.get("checkout")), _norm(o.get("zoo_dir"))
        cells = _cells(o)
        uf = {str(c.get("unsloth_file")) for c in cells.values() if c.get("unsloth_file")}
        zf = {str(c.get("unsloth_zoo_file")) for c in cells.values() if c.get("unsloth_zoo_file")}
        out.append((f"{name} cells imported the state's unsloth", bool(uf) and all(_norm(f).startswith(ck) for f in uf),
                    ", ".join(sorted(uf))[:300] or "no cells"))
        out.append((f"{name} cells imported the state's unsloth_zoo", bool(zf) and all(_norm(f).startswith(zd) for f in zf),
                    ", ".join(sorted(zf))[:300] or "no cells"))
        hips = {str((c.get("versions") or {}).get("hip")) for c in cells.values() if c.get("versions")}
        out.append((f"{name} ran on a HIP torch", bool(hips) and "None" not in hips, ", ".join(sorted(hips))))
        out.append((f"{name} no unknown cell names", not o.get("unknown_cells"), str(o.get("unknown_cells"))))
    return out


def _done(c):
    return c.get("stage") == "done" and c.get("ok") is True and not c.get("error")


def head_is_worse(base, head):
    why = []
    for k, b in _cells(base).items():
        h = _cells(head).get(k) or {}
        if _done(b) and not _done(h):
            why.append(f"{k}: base finished, head {h.get('error') or h.get('stage') or 'missing'}"[:300])
    return bool(why), "; ".join(why) or "no head-only cell failure"


def _fmt(c):
    if not c:
        return "-"
    bits = ["done" if _done(c) else f"ERR {str(c.get('error') or c.get('stage'))[:160]}"]
    for k in ("losses",):
        if c.get(k):
            bits.append(f"loss[0]={c[k][0]:.6g} loss[-1]={c[k][-1]:.6g}")
    if c.get("step_times"):
        st = sorted(c["step_times"][1:] or c["step_times"])
        bits.append(f"median step {st[len(st) // 2]:.4f}s")
    for k in ("is_bfloat16_supported", "model_dtype", "trainer_bf16", "param_digest", "muon_fused_apply_calls",
              "muon_fused_apply_ok_here", "at_import", "_BF16_LACKING_DEVICES", "studio_kernel_error",
              "mamba2_runs_on_triton", "triton_wheel_ok", "pip_kernels", "falcon_is_fast_path_available",
              "peak_alloc_mib", "loss_fwd", "last_argmax", "gen_text", "meta_layers", "all_finite",
              "gated_norm_engaged", "n_linear4bit", "dynamo"):
        if k in c:
            bits.append(f"{k}={str(c[k])[:200]}")
    return "; ".join(bits)


def table(obs):
    names = sorted({k for o in obs.values() if isinstance(o, dict) for k in _cells(o)})
    rows = ["| cell | " + " | ".join(s for s in obs) + " |", "|---|" + "---|" * len(obs)]
    for n in names:
        rows.append(f"| {n} | " + " | ".join(_fmt(_cells(o).get(n)).replace("|", "/") for o in obs.values()) + " |")
    for s, o in obs.items():
        for key in ("pytest_core", "pytest_core_gloo", "pytest_zoo", "pytest_studio"):
            p = (o or {}).get(key)
            if p:
                rows.append(f"\n{s} {key}: passed={p.get('n_passed')} failed={p.get('n_failed')} "
                            f"skipped={p.get('n_skipped')} absent={p.get('absent_at_this_state')} failed_ids={p.get('failed')}")
    return "\n".join(rows)
