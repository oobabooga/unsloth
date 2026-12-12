#!/usr/bin/env python3
"""Criteria for probes/win_blas_probe.py (unslothai/unsloth#22965).

Defect: on Windows gfx1151 a Studio LoRA / QLoRA worker for a 1.7B+ dense model runs on rocBLAS
(preferred_blas_library() is not Cublaslt) because nothing sets TORCH_BLAS_PREFER_HIPBLASLT before torch
loads. Fixed when those workers report Cublaslt (hipBLASLt) and the 0.6B LoRA and full finetuning workers
keep the default backend, every child GEMM stays accurate.
"""

from __future__ import annotations

TITLE = "Windows gfx1151 Studio worker BLAS backend per training config, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows"]
FAST = ("lora_1_7b", "qlora_4b")
KEEP = ("lora_0_6b", "full_1_7b")
TOL = 2e-2


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _lt(o, name):
    child = ((o.get("configs") or {}).get(name) or {}).get("child") or {}
    return "cublaslt" in str(child.get("preferred", "")).lower()


def _child_ok(o, name):
    child = ((o.get("configs") or {}).get(name) or {}).get("child") or {}
    err = child.get("gemm_rel_err")
    return not child.get("error") and isinstance(err, float) and err <= TOL


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe wrote JSON", not (o.get("_missing_output") or o.get("_parse_error")),
                    str(o.get("_probe_rc"))))
        out.append((f"{name}: Windows", str(o.get("platform", "")).startswith("win"), str(o.get("platform"))))
        out.append((f"{name}: ROCm torch", bool(o.get("hip")), f"{o.get('torch')} hip {o.get('hip')}"))
        out.append((f"{name}: gfx1151 visible", o.get("arch") == "gfx1151", str(o.get("arch"))))
        out.append((f"{name}: no rule import error", not o.get("import_error"), str(o.get("import_error"))[:200]))
        bad = [c for c in (FAST + KEEP) if not _child_ok(o, c)]
        out.append((f"{name}: every worker child ran a correct bf16 GEMM", not bad, ", ".join(bad) or "all"))
    return out


def table(obs):
    states = _states(obs)
    rows = ["| config | " + " | ".join(states) + " |", "|---|" + "---|" * len(states)]
    for c in FAST + KEEP:
        cells = []
        for o in states.values():
            r = (o.get("configs") or {}).get(c) or {}
            ch = r.get("child") or {}
            cells.append(f"env {r.get('added_env')} / {ch.get('preferred')} / err {ch.get('gemm_rel_err')}")
        rows.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def base_shows_defect(base):
    return all(not _lt(base, c) for c in FAST)


def head_is_fixed(head):
    return all(_lt(head, c) for c in FAST) and all(not _lt(head, c) for c in KEEP)
