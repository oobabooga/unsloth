#!/usr/bin/env python3
"""Criteria for probes/r9r601_probe.py (codex r9 r6-01). Measurement only: the gates prove the head state ran on
gfx1151 and produced the planned arms; KEEP / KILL is read from the table (engagement counts, s/step, hashes)."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: r9 r6-01 Qwen-Image-2.1 eager QKV shared RDNA rotation (INT8, speed unset)"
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
    out.append(("head 2 count arms", len(_ok(h, "count")) >= 2, str(len(_ok(h, "count")))))
    out.append(("head 6 timed arms", len(_ok(h, "timed")) >= 6, str(len(_ok(h, "timed")))))
    return out


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only; read the table"


def table(obs: dict) -> str:
    L = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        L.append(f"## {name}: {o.get('platform')} torch {o.get('torch')} hip {o.get('hip')} {o.get('gpu')} {o.get('arch')}")
        by = {}
        for r in o.get("arms") or []:
            L.append(f"arm {r.get('tag')} {r.get('variant')} {r.get('round')} rc={r.get('rc')} ok={r.get('ok')} "
                     f"load {r.get('load_s')} tree {r.get('tree')} speed {r.get('speed_optims')} to_q {r.get('to_q_type')} "
                     f"rdna_rot {r.get('to_q_rdna_rotated')} eager_state {r.get('eager_state')} prepare_eager "
                     f"{r.get('prepare_is_eager')} blocks {r.get('n_blocks')} err {r.get('error')}")
            if not r.get("ok"):
                L.append(f"   tail {str(r.get('tail') or '')[-1500:]} tb {str(r.get('traceback') or '')[-1500:]}")
            for x in r.get("gens") or []:
                L.append(f"   gen{x['gen']} step_med {x['step_ms_med']} ms calls {x['calls']} wall {x['wall_s']} "
                         f"peak {x['peak_gib']} qk_fused {x['qk_fused']} rotq {x.get('rotq')} mm {x.get('mm')} "
                         f"shared {x.get('shared')}/{x.get('shared_hit')} sha {x['sha'][:16]} steps {x['step_ms']}")
            g = r.get("gens") or []
            if r.get("round") == "timed" and r.get("ok") and g:
                by.setdefault(r["variant"], []).append(st.median([x["step_ms_med"] for x in g[1:]] or [g[0]["step_ms_med"]]))
        for v, xs in by.items():
            L.append(f"{v}: per-process warm step ms {xs} median {st.median(xs):.1f} spread {max(xs) - min(xs):.1f}")
        shas = {(r.get("variant"), x["gen"]): x["sha"][:16] for r in o.get("arms") or [] for x in r.get("gens") or []}
        if shas:
            L.append(f"shas: {sorted(set(shas.items()))}")
    return "\n".join(L)
