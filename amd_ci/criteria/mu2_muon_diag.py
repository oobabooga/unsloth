#!/usr/bin/env python3
"""Diagnostic for unsloth PR 22123 (Studio recipes default to optim="muon"): does UnslothMuon train on gfx1151 ROCm,
next to adamw_8bit. The PR changes no Core code, so base and head run identical cells; never judges the PR."""
from __future__ import annotations
TITLE = "Diagnostic: Unsloth Muon vs adamw_8bit LoRA SFT on gfx1151 (Qwen3-0.6B, 30 steps)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu"]
CELLS = ("muon", "adamw_8bit")


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        cells = o.get("cells") or {}
        hip = [c.get("hip") for c in cells.values() if c.get("hip")]
        out.append((f"{name} ran on ROCm", bool(hip), str(hip[:1]) or str(o)[:300]))
        out.append((f"{name} produced both cells", all(t in cells for t in CELLS), ", ".join(sorted(cells))))
    return out


def _f(v, n = 4):
    return "-" if v is None else (f"{v:.{n}f}" if isinstance(v, float) else str(v))


def table(obs):
    rows = ["| state | cell | 4bit | optimizer | stage | steps | finite | loss first | loss last | loss min | gn first | gn last | peak GB | s/step | NS triton calls | ns dtype | hip | device | error |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for t in CELLS:
            c = (o.get("cells") or {}).get(t) or {}
            L, G = c.get("losses") or [], c.get("grad_norms") or []
            rows.append(f"| {name} | {t} | {c.get('load_in_4bit')} | {c.get('opt_cls', '-')} | {c.get('stage')} | {len(L)} | {c.get('finite')} "
                        f"| {_f(L[0] if L else None)} | {_f(L[-1] if L else None)} | {_f(min(L) if L else None)} | {_f(G[0] if G else None)} "
                        f"| {_f(G[-1] if G else None)} | {_f(c.get('peak_gb'), 2)} | {_f(c.get('sec_per_step'), 2)} "
                        f"| {c.get('half_gram_triton_calls')} | {c.get('ns_dtype_resolved', '-')} | {c.get('hip', '-')} | {c.get('device', '-')} "
                        f"| {(c.get('error') or '')[:200]} |")
    rows.append("")
    rows.append("bnb smoke: " + "; ".join(f"{n}={(obs.get(n) or {}).get('bnb')}" for n in ("base", "head")))
    for name in ("base", "head"):
        for t in CELLS:
            c = ((obs.get(name) or {}).get("cells") or {}).get(t) or {}
            rows.append(f"\n{name}/{t} losses: {[round(x, 4) for x in c.get('losses') or []]}")
            rows.append(f"{name}/{t} grad_norms: {[round(x, 4) for x in (c.get('grad_norms') or []) if x is not None]}")
            if c.get("traceback"):
                rows.append(f"{name}/{t} traceback:\n```\n{c['traceback'][-1500:]}\n```")
    return "\n".join(rows)


def head_is_worse(base, head):
    c = (head.get("cells") or {}).get("muon") or {}
    L = c.get("losses") or []
    dec = bool(L) and len(L) >= 10 and sum(L[-5:]) / 5 < sum(L[:5]) / 5
    return False, (f"diagnostic only: head muon opt={c.get('opt_cls')} finite={c.get('finite')} "
                   f"decreasing(first5 vs last5)={dec} steps={len(L)}")
