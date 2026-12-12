#!/usr/bin/env python3
"""Criteria for probes/r7r5_probe.py (codex r7 round 5). Measurement only: the gates prove both states ran on gfx1151
and produced every planned observation; KEEP / KILL is read from the table (hash, peak, time per state / arm)."""

from __future__ import annotations

import statistics as st

TITLE = "gfx1151: r7 5-2 Qwen-Image-2.1 solo RoPE row mapping (Linux) / 5-3 LTX edge gather order (Windows)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows", "exclusive_gpu", "nvidia", "multi_gpu"]


def _ltx_ok(o):
    return [r for r in o.get("ltx") or [] if r.get("rc") == 0 and len(r.get("runs") or []) == 2]


def _arms_ok(o):
    return [r for r in o.get("arms") or [] if r.get("round") == "timed" and r.get("ok")]


def gates(obs: dict) -> list:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name} gfx1151", str(o.get("arch") or "").startswith("gfx1151"), str(o.get("arch"))))
        parts = str(o.get("parts") or "").split(",")
        if "q21" in parts:
            m = o.get("micro") or {}
            out.append((f"{name} micro", m.get("rc") == 0 and bool(m.get("cases")), str(m.get("error") or m.get("rc"))))
            if name == "head":
                out.append(("head 6 timed arms", len(_arms_ok(o)) >= 6, str(len(_arms_ok(o)))))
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
        m = o.get("micro")
        if m:
            L.append(f"micro rc={m.get('rc')} fusion {m.get('fusion')} has_solo {m.get('has_solo')} err {m.get('error')} "
                     f"{str(m.get('tail') or '')[-800:]}")
            for c, v in (m.get("cases") or {}).items():
                L.append(f"  {c}: {v}")
        by = {}
        for r in o.get("arms") or []:
            g = r.get("gens") or []
            L.append(f"arm {r.get('tag')} {r.get('variant')} {r.get('round')} rc={r.get('rc')} ok={r.get('ok')} "
                     f"load {r.get('load_s')} tree {r.get('tree')} err {r.get('error')} {str(r.get('tail') or '')[-800:]}")
            for x in g:
                L.append(f"   gen{x['gen']} step_med {x['step_ms_med']} ms calls {x['calls']} wall {x['wall_s']} "
                         f"peak {x['peak_gib']} qk_fused {x['qk_fused']} qk_solo {x['qk_solo']} sha {x['sha'][:16]}")
            if r.get("round") == "timed" and r.get("ok"):
                by.setdefault(r["variant"], []).append(st.median([x["step_ms_med"] for x in g[1:]] or [g[0]["step_ms_med"]]))
        for v, xs in by.items():
            L.append(f"{v}: per-process warm step ms {xs} median {st.median(xs):.1f}")
        shas = {(r.get("variant"), x["gen"]): x["sha"][:16] for r in o.get("arms") or [] for x in r.get("gens") or []}
        if shas:
            L.append(f"shas: {sorted(set(shas.items()))}")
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
                         f"{[round(p, 3) for p in pk]}; gathers {[r['runs'][i].get('gathers') for r in ok]}; "
                         f"sha {sorted({r['runs'][i]['sha'][:16] for r in ok})}")
    return "\n".join(L)
