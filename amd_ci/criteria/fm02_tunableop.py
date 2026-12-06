#!/usr/bin/env python3
"""FM1926-02 diagnostic (regression mode, never judges a PR): torch 2.15 TunableOp wildcard fallback for variable token
counts vs the current gfx1151 default (hipBLASLt, TunableOp off), Core bf16 LoRA. Head state only."""
from __future__ import annotations

TITLE = "FM1926-02: TunableOp wildcard fallback vs default on variable-length LoRA (gfx1151, torch 2.15)"
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def _med(xs):
    xs = sorted(xs)
    n = len(xs)
    return None if not n else (xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2]))


def summarise(M):
    s = {}
    for r in M.get("time") or []:
        if r.get("tok_per_s"):
            s.setdefault(r["arm"], []).append(r["tok_per_s"])
    return {k: {"n": len(v), "med_tok_s": _med(v), "spread": (max(v) - min(v)) / _med(v)} for k, v in s.items()}


def gates(obs):
    h = obs.get("head") or {}
    out = [("head built its environment", not (h.get("env") or {}).get("error"), str((h.get("env") or {}).get("error"))[:300])]
    models = h.get("models") or {}
    out.append(("models present", bool(models), ",".join(models)))
    for name, M in models.items():
        tu = M.get("tune") or {}
        v = tu.get("versions") or {}
        out.append((f"{name}: torch 2.15 ROCm gfx1151", str(v.get("torch", "")).startswith("2.15") and str(v.get("arch", "")).startswith("gfx1151"),
                    f"torch {v.get('torch')} hip {v.get('hip')} arch {v.get('arch')}"))
        out.append((f"{name}: tuned", (tu.get("n_results") or 0) > 0, f"{tu.get('n_results')} results, native wild {tu.get('n_wild_native')}, {tu.get('tune_s')} s"))
        t = M.get("time") or []
        done = [r for r in t if r.get("tok_per_s")]
        out.append((f"{name}: every timing process finished", bool(t) and len(done) == len(t), f"{len(done)}/{len(t)}"))
        out.append((f"{name}: tables unchanged", all((M.get("tables_unchanged") or {"x": False}).values()), str(M.get("tables_unchanged"))))
    return out


def table(obs):
    h = obs.get("head") or {}
    rows = ["| model | arm | runs | median tok/s | spread |", "|---|---|---|---|---|"]
    for name, M in (h.get("models") or {}).items():
        for arm, s in summarise(M).items():
            rows.append(f"| {name} | {arm} | {s['n']} | {s['med_tok_s']:.1f} | {s['spread'] * 100:.2f}% |")
    return "\n".join(rows)


def head_is_worse(base, head):
    parts = []
    for name, M in (head.get("models") or {}).items():
        s = summarise(M)
        d = (s.get("default") or {}).get("med_tok_s")
        for arm in ("exact", "wild_native", "wild_synth"):
            if d and (s.get(arm) or {}).get("med_tok_s"):
                parts.append(f"{name} {arm}: {(s[arm]['med_tok_s'] / d - 1) * 100:+.2f}%")
    return False, "diagnostic only, no PR judged; " + "; ".join(parts)
