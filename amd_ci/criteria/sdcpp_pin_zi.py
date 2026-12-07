#!/usr/bin/env python3
"""Criteria for probes/sdcpp_pin_probe.py run with --skip-h3 --zi-engine sd_cpp: Z-Image Turbo GGUF through
Studio's native sd.cpp image route (engine pinned to sd_cpp), old pin (base) vs new pin (head).
Regression = the head fails to render, or renders different pixels from the base on the same build route."""
from __future__ import annotations

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location("_pin_main", Path(__file__).with_name("sdcpp_pin.py"))
_m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_m)

TITLE = "Studio sd.cpp pin udcf9aa9 -> ucfeb012 on gfx1151: Z-Image Turbo through Studio's sd.cpp image route"
MODE = "regression"
NEEDS = ["gpu", "rocm"]
table = _m.table


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        zs = o.get("zi_studio") or {}
        out.append((f"{name}: ROCm torch on the GPU", bool(o.get("hip")) and bool(o.get("cuda_available")),
                    f"torch {o.get('torch')} hip {o.get('hip')} {o.get('arch')}"))
        out.append((f"{name}: Studio activated the sd.cpp engine", zs.get("active_engine") == "sd_cpp",
                    f"{zs.get('active_engine')} {o.get('zi_studio_error') or ''}"[:300]))
        out.append((f"{name}: base rendered (control)" if name == "base" else f"{name}: install record read",
                    float(((zs.get("image") or {}).get("std")) or 0) > 5.0 if name == "base"
                    else bool(zs.get("install_record")), str(zs.get("image") or zs.get("install_record"))[:200]))
    return out


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    b, h = (base.get("zi_studio") or {}), (head.get("zi_studio") or {})
    bi, hi = b.get("image") or {}, h.get("image") or {}
    rendered = float(hi.get("std") or 0) > 5.0
    same = bi.get("px_sha") is not None and bi.get("px_sha") == hi.get("px_sha")
    detail = (f"base {b.get('install_record')} load {b.get('load_s')} s render {b.get('render_s')} s px {bi.get('px_sha')}; "
              f"head {h.get('install_record')} load {h.get('load_s')} s render {h.get('render_s')} s px {hi.get('px_sha')}; "
              f"identical={same}")
    return (not rendered) or (not same), detail
