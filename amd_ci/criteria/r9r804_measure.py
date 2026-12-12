#!/usr/bin/env python3
"""Criteria for probes/r9r804_probe.py (codex r9 r8-04). Measurement only: the gates prove the head state ran on
gfx1151, the Triton conv3d routed, and the planned arms finished; the verdict is read from the table."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: r9 r8-04 ROCm Triton Conv3d pack cache owner key (Wan 2.2 VAE, parking)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows", "exclusive_gpu", "nvidia", "multi_gpu"]


def _ok(o, rnd):
    return [r for r in o.get("arms") or [] if r.get("round") == rnd and r.get("ok")]


def gates(obs: dict) -> list:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} gfx1151", str(o.get("arch") or "").startswith("gfx1151"), str(o.get("arch"))))
    h = obs.get("head") or {}
    out.append(("head 2 check arms", len(_ok(h, "check")) >= 2, str(len(_ok(h, "check")))))
    want = 0 if h.get("order") == "" else 6
    out.append((f"head {want} timed arms", len(_ok(h, "timed")) >= want, str(len(_ok(h, "timed")))))
    routed = [d.get("routed", 0) for r in _ok(h, "timed") + _ok(h, "check") for d in r.get("decodes") or [] if d["tag"] == "warm1"]
    out.append(("triton routed", bool(routed) and min(routed) > 0, str(routed)))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only; read the table"


def table(obs: dict) -> str:
    L = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        L.append(f"## {name}: {o.get('platform')} torch {o.get('torch')} hip {o.get('hip')} {o.get('gpu')} {o.get('arch')}")
        by: dict = {}
        for r in o.get("arms") or []:
            L.append(f"arm {r.get('tag')} {r.get('variant')} {r.get('round')} rc={r.get('rc')} ok={r.get('ok')} "
                     f"tree {r.get('tree')} key_fields {r.get('key_fields')} installed {r.get('installed')} "
                     f"conv3d {r.get('n_conv3d')} load {r.get('load_s')} err {r.get('error')}")
            if not r.get("ok"):
                L.append(f"   tail {str(r.get('tail') or '')[-1500:]} tb {str(r.get('traceback') or '')[-2500:]}")
            for p in r.get("parks") or []:
                L.append(f"   park {p}")
            for d in r.get("decodes") or []:
                L.append(f"   decode {d}")
            for c in r.get("compare") or []:
                L.append(f"   compare {c}")
            if r.get("round") == "timed" and r.get("ok"):
                for d in r.get("decodes") or []:
                    by.setdefault((r["variant"], d["tag"]), []).append(d["s"])
        for (v, tag), xs in sorted(by.items()):
            L.append(f"{v} {tag}: s {xs} median {st.median(xs):.3f} spread {max(xs) - min(xs):.3f}")
    return "\n".join(L)
