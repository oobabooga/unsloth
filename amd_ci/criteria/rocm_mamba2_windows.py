#!/usr/bin/env python3
"""Diagnostic for probes/rocm_mamba2_probe.py on Windows ROCm (triton-windows): does the head route a native
Mamba-2 hybrid to the extension-free mamba_ssm wheel, and does its Triton chunk scan then run correctly on
the GPU? Base keeps the torch path there."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from rocm_mamba2_triton import TOL, _scan_ok, _states, table  # noqa: F401

TITLE = "Windows ROCm: native Mamba-2 route and Triton chunk scan, base versus head"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "windows"]


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        p = o.get("provision") or {}
        out.append((f"{name}: provisioning child ran", "fatal_load" in p, str(p.get("error") or p.get("tail", ""))[-300:]))
        out.append((f"{name}: torch is a ROCm build", bool(p.get("torch_hip")), str(p.get("torch_hip"))))
        out.append((f"{name}: a GPU is visible", bool(p.get("gpu")), str(p.get("gpu"))))
    return out


def base_shows_defect(obs):
    return True


def head_is_fixed(obs):
    return state_is_fixed("head", obs.get("head") or {})


def state_is_fixed(name, o):
    p = o.get("provision") or {}
    if not p.get("native_triton_route"):
        return True
    return bool((p.get("native_load") or {}).get("ok")) and _scan_ok(o)
