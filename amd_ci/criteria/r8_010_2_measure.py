#!/usr/bin/env python3
"""Criteria for probes/r8_010_2_probe.py (codex r8 r8-010-2). Measurement only: gates prove the head state ran on
gfx1151, every arm finished, the control arms routed to Triton and every injection fired; the verdict is read from
the table."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: r8-010-2 ROCm Triton Conv3d HIP allocation failure stays retryable (Wan 2.2 VAE)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows", "exclusive_gpu", "nvidia", "multi_gpu"]


def _arms(o):
    return o.get("arms") or []


def gates(obs: dict) -> list:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} gfx1151", str(o.get("arch") or "").startswith("gfx1151"), str(o.get("arch"))))
    h = obs.get("head") or {}
    arms = _arms(h)
    bad = [r.get("tag") for r in arms if not r.get("ok")]
    out.append(("all arms ok", len(arms) >= 20 and not bad, f"{len(arms)} arms, failed {bad}"))
    ctrl = [r.get("final_routed", 0) for r in arms if r.get("inject") == "none" and r.get("round") in ("warm", "ctrl")]
    out.append(("controls routed", bool(ctrl) and min(ctrl) > 0, str(ctrl)))
    fired = [(r.get("tag"), bool(r.get("decodes") and r["decodes"][-1].get("marks"))) for r in arms if r.get("round") == "inject"]
    out.append(("injections fired", bool(fired) and all(f for _, f in fired), str(fired)))
    trees = {r.get("variant"): r.get("has_hip_oom") for r in arms}
    out.append(("trees distinct", trees.get("B") is False and trees.get("H") is True, str(trees)))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only; read the table"


def table(obs: dict) -> str:
    L = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        L.append(f"## {name}: {o.get('platform')} torch {o.get('torch')} hip {o.get('hip')} {o.get('gpu')} {o.get('arch')}")
    h = obs.get("head") or {}
    L.append("")
    L.append("| arm | tree | inject | round | final routed | final s | decodes (routed/cold/err/mem, s) | counts |")
    L.append("|---|---|---|---|---:|---:|---|---|")
    warm: dict = {}
    for r in _arms(h):
        ds = r.get("decodes") or []
        seq = " ".join(
            f"{d.get('routed', 0)}/{d.get('fallback_cold', 0)}/{d.get('fallback_error', 0)}/{d.get('fallback_memory', 0)},{d['s']}"
            for d in ds
        )
        L.append(f"| {r.get('tag')} | {r.get('variant')} | {r.get('inject')} | {r.get('round')} | {r.get('final_routed')} | "
                 f"{r.get('final_s')} | {seq} | {r.get('counts')} |")
        if r.get("round") in ("ctrl", "warm") and r.get("ok") and ds:
            warm.setdefault(r["variant"], []).append(ds[-1]["s"])
    for v, xs in sorted(warm.items()):
        L.append(f"control steady decode {v}: {xs} median {st.median(xs):.3f} spread {max(xs) - min(xs):.3f}")
    L.append("")
    for r in _arms(h):
        L.append(f"### {r.get('tag')} rc={r.get('rc')} ok={r.get('ok')} wall {r.get('wall')} tree {r.get('tree')} "
                 f"gated {r.get('gated')} installed {r.get('installed')} err {r.get('error')}")
        for d in r.get("decodes") or []:
            L.append(f"   decode {d}")
        L.append(f"   selfcheck state {r.get('state_selfcheck')}")
        for ln in r.get("conv_log") or []:
            L.append(f"   log {ln[:400]}")
        if not r.get("ok"):
            L.append(f"   tail {str(r.get('tail') or '')[-1500:]} tb {str(r.get('traceback') or '')[-2500:]}")
    return "\n".join(L)
