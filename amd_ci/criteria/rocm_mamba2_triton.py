#!/usr/bin/env python3
"""Criteria for probes/rocm_mamba2_probe.py. Base shows the defect: on ROCm with no hipcc, a Mamba-2 load that
needs mamba_ssm fails. Head is fixed: the same load succeeds by installing the extension-free mamba_ssm wheel,
whose Triton chunk scan runs on the GPU and matches a torch sequential-scan reference (fwd finite, grads finite)."""

from __future__ import annotations

TITLE = "ROCm without hipcc: Mamba-2 provisioning and Triton chunk scan, base versus head"
MODE = "differential"
NEEDS = ["gpu", "rocm"]
TOL = {"torch.float32": 5e-2, "torch.bfloat16": 1.0}


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        p = o.get("provision") or {}
        out.append((f"{name}: provisioning child ran", "fatal_load" in p, str(p.get("error") or p.get("tail", ""))[-300:]))
        out.append((f"{name}: torch is a ROCm build", bool(p.get("torch_hip")), str(p.get("torch_hip"))))
        out.append((f"{name}: a GPU is visible", bool(p.get("gpu")), str(p.get("gpu"))))
        out.append((f"{name}: hipcc hidden from the load", p.get("hipcc_on_path") is None, str(p.get("hipcc_on_path"))))
    return out


def _scan_ok(o):
    k = o.get("kernel") or {}
    scan = k.get("scan") or {}
    if not scan or k.get("error"):
        return False
    for dt, r in scan.items():
        if not (r.get("finite") and r.get("grad_finite") and r.get("grad_norm", 0) > 0):
            return False
        if r.get("max_abs_err", 1e9) > TOL.get(dt, 1.0):
            return False
    return True


def base_shows_defect(obs):
    o = obs.get("base") or {}
    return not ((o.get("provision") or {}).get("fatal_load") or {}).get("ok", False)


def head_is_fixed(obs):
    return state_is_fixed("head", obs.get("head") or {})


def state_is_fixed(name, o):
    p = o.get("provision") or {}
    return bool((p.get("fatal_load") or {}).get("ok")) and bool(p.get("fatal_triton_route")) and _scan_ok(o)


def table(obs):
    rows = ["| state | native Triton route | fatal Triton route | fatal load | installed / error | mamba_ssm | selective_scan_cuda | scan fp32 err | scan bf16 err |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        p = o.get("provision") or {}
        f = p.get("fatal_load") or {}
        k = o.get("kernel") or {}
        sc = k.get("scan") or {}
        e32 = (sc.get("torch.float32") or {}).get("max_abs_err")
        e16 = (sc.get("torch.bfloat16") or {}).get("max_abs_err")
        detail = ",".join(f.get("installed") or []) if f.get("ok") else str(f.get("error"))[:240]
        rows.append(f"| {name} | {p.get('native_triton_route')} | {p.get('fatal_triton_route')} | {f.get('ok')} | {detail} | "
                    f"{k.get('mamba_ssm')} | {k.get('selective_scan_cuda')} | {e32} | {e16} |")
    return "\n".join(rows)
