#!/usr/bin/env python3
"""G884 diagnostic (never judges a PR): bitsandbytes fused 4-bit GEMM vs Unsloth dequantize + GEMM on gfx1151."""
from __future__ import annotations

TITLE = "AW9 G884: bitsandbytes fused 4-bit GEMM vs dequantize + GEMM on gfx1151 (Qwen3-4B/8B shapes, M sweep, e2e decode)"
DIAGNOSTIC = True
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def _runs(obs):
    return (obs or {}).get("runs") or {}


def gates(obs):
    h = obs.get("head") or {}
    runs = _runs(h)
    out = [("head built venv + zoo", bool(h.get("zoo_git_head")) and not h.get("error"), str(h.get("error") or (h.get("build") or {}).get("error"))[:300]),
           ("at least one bnb variant measured", any((r.get("cell") or {}).get("micro") or (r.get("cell") or {}).get("e2e") for r in runs.values()),
            str({k: (r.get("cell") or {}).get("stage") for k, r in runs.items()}))]
    for k, r in runs.items():
        v = (r.get("cell") or {}).get("versions") or {}
        out.append((f"{k}: imported this state's checkouts", "_w" in str(v.get("zoo_file")) and "site-packages" not in str(v.get("unsloth_file")),
                    f"{v.get('unsloth_file')} | {v.get('zoo_file')}"))
    return out


def _table(st, obs):
    rows = [f"# {st}: unsloth {obs.get('unsloth_git_head')} zoo {obs.get('zoo_git_head')} env {(obs.get('build') or {}).get('env')}"]
    for k, r in _runs(obs).items():
        c = r.get("cell") or {}
        rows.append(f"## {k}: install rc {r.get('install_rc')} stage {c.get('stage')} versions {c.get('versions')} err {str(c.get('error'))[:400]}")
        rows.append("| dtype | model | proj | M | bnb_custom | deq us | fused us | speedup | aa D | aa F | spreadmax | mem fused | mem deq glob | mem deq noglob | err fused | err deq |")
        rows.append("|" + "---|" * 16)
        for m in c.get("micro") or []:
            if m.get("error"):
                rows.append(f"| {m['dtype']} | {m['model']} | {m['proj']} | {m['M']} | ERROR {m['error'][:120]} |")
                continue
            sp = max((m.get("spread") or {}).values() or [0])
            rows.append(f"| {m['dtype']} | {m['model']} | {m['proj']} | {m['M']} | {m.get('bnb_custom')} | {m['us_deq']:.1f} | {m['us_fused']:.1f} | {m['speedup']:.3f} | {m['aa_D']:.3f} | {m['aa_F']:.3f} | {sp:.3f} | {m['mem_fused']} | {m['mem_deq_global']} | {m['mem_deq_noglobal']} | {m['err_fused']:.4g} | {m['err_deq']:.4g} |")
        for g in ((c.get("e2e") or {}).get("gen") or []):
            rows.append(f"- e2e B={g['B']} L={g['prompt_len']}: s {g['s']} tok/s {g['tok_per_s']} prefill {g['prefill_s']} engaged {g['engaged']} match {g['tok_match_vs_16']} all {g['s_all']}")
        if c.get("traceback"):
            rows.append("```\n" + str(c["traceback"])[-1500:] + "\n```")
        if not c:
            rows.append("```\n" + str(r.get("log_tail") or r.get("install_tail"))[-2000:] + "\n```")
    return rows


def table(obs):
    rows = []
    for st in ("base", "head"):
        o = obs.get(st) or {}
        if o and not o.get("_skipped"):
            rows += _table(st, o)
    return "\n".join(rows)


def head_is_worse(base, head):
    return False, "diagnostic only, no PR judged"
