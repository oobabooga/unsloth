#!/usr/bin/env python3
"""Criteria G927 (DIAGNOSTIC): unsloth + unsloth-zoo main, feature cells on gfx1151 (GGUF LoRA, layer offload,
disk tier, int8 LoRA base, fp8 paths). Base arm runs nothing; the head arm runs g927_run.py. The table is the result."""
from __future__ import annotations

TITLE = "G927 GGUF training / offload / disk tier / INT8 LoRA / FP8 on gfx1151, unsloth + zoo main"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia", "multi_gpu", "discrete_gpu", "exclusive_gpu"]


def _arms(o):
    return (o or {}).get("arms") or {}


def gates(obs):
    out = []
    o = obs.get("head") or {}
    env = ((o.get("env") or {}).get("env") or {})
    out.append(("head: environment on gfx1151 HIP torch",
                "gfx1151" in str(env.get("arch")) and bool(env.get("hip")) and not (o.get("env") or {}).get("error"),
                str(env)[:400] + " " + str((o.get("env") or {}).get("error") or "")[:300]))
    a = _arms(o).get("head") or {}
    out.append(("head: arm checked out at the pinned SHAs",
                bool(a) and a.get("unsloth_git_head") == a.get("unsloth_sha") and a.get("zoo_git_head") == a.get("zoo_sha"),
                f"u {a.get('unsloth_git_head')} z {a.get('zoo_git_head')} {a.get('error') or ''}"))
    g = (a.get("cells") or {}).get("g927") or {}
    out.append(("head: g927 driver produced cells", bool(g.get("cells")), str(list((g.get("cells") or {}).keys()))))
    pu = str((a.get("paths") or {}).get("unsloth", "?")).replace("\\", "/")
    pz = str((a.get("paths") or {}).get("zoo", "?")).replace("\\", "/")
    for c, r in (g.get("cells") or {}).items():
        v = r.get("versions") or {}
        if v:
            uf = str(v.get("unsloth_file") or "").replace("\\", "/")
            zf = str(v.get("zoo_file") or "").replace("\\", "/")
            out.append((f"head/{c}: imported the arm's checkouts", uf.startswith(pu) and zf.startswith(pz), f"{uf} | {zf}"))
    return out


def _f(x, nd = 4):
    return f"{x:.{nd}f}" if isinstance(x, (int, float)) and not isinstance(x, bool) else str(x)


def _swap(r):
    s = r.get("swap_after_train") or r.get("swap_after_peft") or r.get("swap_after_load") or []
    if isinstance(s, list) and s:
        x = s[0]
        return (f"{x.get('swapped')}/{x.get('total_layers')} swapped, host {_f((x.get('host_bytes') or 0) / 2**30, 2)} GiB, "
                f"disk {x.get('disk_layers')} layers {_f((x.get('disk_bytes') or 0) / 2**30, 2)} GiB reads {x.get('disk_reads')}")
    return "-" if not s else str(s)[:120]


def table(obs):
    a = _arms(obs.get("head")).get("head") or {}
    g = (a.get("cells") or {}).get("g927") or {}
    env = (((obs.get("head") or {}).get("env") or {}).get("env") or {})
    rows = [f"- arm head: unsloth {a.get('unsloth_git_head')} zoo {a.get('zoo_git_head')}", f"- env: {env}", "",
            "| cell | rc | stage | error | loss first -> last | s/step | peak alloc GB | host RSS GB | offload | gen cache==nocache / answer | extra |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, r in (g.get("cells") or {}).items():
        gen = r.get("gen") or {}
        extra = []
        if r.get("fp8_lora_recipe"):
            extra.append(f"recipe {r['fp8_lora_recipe']}")
        if r.get("base_layer_types"):
            extra.append(f"base {r['base_layer_types']} marks {r.get('base_layer_marks')}")
        if r.get("packed") is not None:
            extra.append(f"packed {r.get('packed')}")
        if r.get("adapter_files"):
            extra.append(f"adapter {r['adapter_files']} lora_B nonzero {r.get('adapter_lora_b_nonzero')}")
        if r.get("scaled_mm"):
            extra.append(str(r["scaled_mm"])[:600])
        if r.get("spill_after_exit") is not None:
            extra.append(f"spill mid {r.get('spill_open_mid')} after exit {r.get('spill_after_exit')}")
        if r.get("linear_types"):
            extra.append(f"linears {r['linear_types']}")
        err = (str(r.get("error_type") or "") + ": " + str(r.get("error") or "")[:300]) if r.get("error") else ""
        rows.append(f"| {c} | {r.get('rc')} | {r.get('stage')} | {err} | {_f(r.get('loss_first'))} -> {_f(r.get('loss_last'))} | "
                    f"{_f(r.get('s_per_step'))} | {r.get('peak_alloc_gb')} | {r.get('peak_host_rss_gb')} | {_swap(r)} | "
                    f"{gen.get('match')} / {gen.get('answer_ok')} {str((gen.get('cache') or {}).get('text'))[:40]!r} | {'; '.join(extra)[:900]} |")
    rows.append("")
    for c, r in (g.get("cells") or {}).items():
        rows.append(f"- {c} Unsloth lines: {[x[:220] for x in (r.get('unsloth_lines') or [])[:14]]}")
        if r.get("error") or r.get("rc") not in (0,):
            rows.append("```\n" + str(r.get("traceback") or r.get("log_tail") or "")[-1800:] + "\n```")
    return "\n".join(rows)


def head_is_worse(base, head):
    h = _arms(head).get("head") or {}
    if not ((h.get("cells") or {}).get("g927") or {}).get("cells"):
        return True, "head arm ran no g927 cell"
    return False, "DIAGNOSTIC: see the G927 table"
