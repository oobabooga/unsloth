#!/usr/bin/env python3
"""G872 diagnostic (never judges a PR): triton_kernels MXFP4 matmul_ogs on gfx1151 with the zoo _self_check hip gate
lifted; GPT-OSS-20B expert shapes, native matmul_ogs forward vs exact dequant forward. Head state only."""
from __future__ import annotations

TITLE = "AW8 G872: triton_kernels MXFP4 matmul_ogs on gfx1151 (self-check with the hip gate lifted, GPT-OSS expert fwd+bwd and decode A/B vs dequant)"
DIAGNOSTIC = True
MODE = "regression"
NEEDS = ["rocm", "gpu", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def gates(obs):
    h = obs.get("head") or {}
    runs = h.get("runs") or {}
    out = [("head checked out unsloth + zoo", bool(h.get("zoo_git_head")) and not h.get("error"), str(h.get("error") or h.get("paths"))[:300]),
           ("at least one venv measured", any((r.get("cell") or {}).get("stage") not in (None, "import") for r in runs.values()),
            str({k: (r.get("cell") or {}).get("stage") for k, r in runs.items()}))]
    for k, r in runs.items():
        c = r.get("cell") or {}
        v = c.get("versions") or {}
        out.append((f"{k}: imported this state's checkouts", "_w" in str(v.get("unsloth_file")) and "_w" in str(v.get("zoo_file")),
                    f"{v.get('unsloth_file')} | {v.get('zoo_file')}"))
    return out


def table(obs):
    h = obs.get("head") or {}
    rows = [f"- unsloth {h.get('unsloth_git_head')} zoo {h.get('zoo_git_head')}"]
    for k, r in (h.get("runs") or {}).items():
        c = r.get("cell") or {}
        rows.append(f"## {k}: triton {r.get('triton')} tk preinstalled {r.get('triton_kernels_preinstalled')} install {r.get('install_attempts')}")
        rows.append(f"- versions {c.get('versions')} backend {c.get('backend')} stage {c.get('stage')} error {str(c.get('error'))[:400]}")
        sc = c.get("selfcheck") or {}
        rows.append(f"- gate as shipped {c.get('gate_as_shipped')}; self-check lifted {sc.get('self_check_lifted')} layout {sc.get('layout')} worst rel {sc.get('worst_rel')} err {sc.get('error')} {sc.get('detail_error')}")
        tr = c.get("train") or {}
        rows.append(f"- train T=1024 native_ok_as_shipped {c.get('native_ok_as_shipped')} layout {c.get('train_layout')}: out rel {tr.get('out_rel')} grad rel {tr.get('grad_x_rel')} finite {tr.get('finite')} s {tr.get('s_fwd_bwd')} native speedup {tr.get('native_speedup')} err {tr.get('native_error')}")
        for T, d in (c.get("decode") or {}).items():
            rows.append(f"- decode T={T}: ogs rel {d.get('ogs_rel')} native fwd rel {d.get('native_fwd_rel')} s {d.get('s')} ogs speedup {d.get('ogs_speedup')} err {str(d.get('error'))[:300]}")
        for key in ("traceback",):
            if c.get(key):
                rows.append("```\n" + str(c[key])[-1500:] + "\n```")
        for blk in (sc.get("traceback"), sc.get("detail_traceback"), tr.get("native_traceback")):
            if blk:
                rows.append("```\n" + str(blk)[-1500:] + "\n```")
        if not c:
            rows.append("```\n" + str(r.get("log_tail") or r.get("install_tail") or r.get("error"))[-2000:] + "\n```")
    return "\n".join(rows)


def head_is_worse(base, head):
    parts = []
    for k, r in ((head or {}).get("runs") or {}).items():
        c = r.get("cell") or {}
        tr = c.get("train") or {}
        parts.append(f"{k}: selfcheck {(c.get('selfcheck') or {}).get('self_check_lifted')}, train out rel {tr.get('out_rel')}, native speedup {tr.get('native_speedup')}")
    return False, "diagnostic only, no PR judged; " + "; ".join(parts)
