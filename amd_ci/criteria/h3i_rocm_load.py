#!/usr/bin/env python3
"""Criteria for probes/h3i_rocm_load_probe.py.

Defect (base): on a ROCm torch host the image route asks for the ROCm sd.cpp build; the pinned mirror release ships
none, so the upstream master-982 ROCm build installs, which predates MiniMax-H3-Image, and the GGUF load is refused
("the installed sd.cpp build predates 'minimax-h3-image' support").

Fixed (head): the same load asks for and installs the pinned mirror's Vulkan build, which carries the H3-Image marker,
activates the native engine, loads and renders one non-blank image. Load and render seconds are recorded.
"""

from __future__ import annotations

TITLE = "MiniMax-H3-Image GGUF through Studio's sd.cpp route on a ROCm torch host (gfx1151)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "vulkan"]

_PREDATES = "predates 'minimax-h3-image' support"


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name}: worker ran (no harness error)", not o.get("probe_error") or _PREDATES in str(
            o.get("select_error") or ""), str(o.get("probe_error") or "ok")[:300]))
        out.append((f"{name}: ROCm torch on the GPU", bool(o.get("hip")) and bool(o.get("cuda_available")),
                    f"torch {o.get('torch')} hip {o.get('hip')} gpu {o.get('gpu')} {o.get('arch')}"))
        out.append((f"{name}: family is minimax-h3-image", o.get("family") == "minimax-h3-image",
                    str(o.get("family"))))
        if o.get("platform", "").startswith("linux"):
            out.append((f"{name}: host ROCm 7 runtime resolvable (a ROCm userspace host)",
                        o.get("rocm_runtime_missing_sonames") == [],
                        f"missing {o.get('rocm_runtime_missing_sonames')}, from {(o.get('host_rocm') or {}).get('sonames')}"))
        out.append((f"{name}: the image route asks for ROCm", o.get("image_install_accelerator") == "rocm",
                    str(o.get("image_install_accelerator"))))
    return out


def base_shows_defect(base: dict) -> tuple[bool, str]:
    err = str(base.get("select_error") or "")
    accel = base.get("installed_accelerator")
    rec = base.get("install_record") or {}
    ok = _PREDATES in err and accel == "rocm" and base.get("binary_runs_family") is False
    return ok, (f"select_error={err[:200]!r}, installed={accel} {rec.get('repo')} {rec.get('tag')}, "
                f"binary carries marker={base.get('binary_runs_family')}")


def head_is_fixed(head: dict) -> tuple[bool, str]:
    rec = head.get("install_record") or {}
    img = head.get("image") or {}
    ok = (
        not head.get("select_error")
        and head.get("active_engine") == "sd_cpp"
        and head.get("installed_accelerator") == "vulkan"
        and head.get("running_accelerator") == "vulkan"
        and head.get("binary_runs_family") is True
        and head.get("load_s") is not None
        and head.get("render_s") is not None
        and head.get("n_images", 0) >= 1
        and float(img.get("std") or 0.0) > 5.0
    )
    return ok, (f"engine={head.get('active_engine')}, installed={head.get('installed_accelerator')} "
                f"{rec.get('repo')} {rec.get('tag')}, running={head.get('running_accelerator')}, "
                f"marker={head.get('binary_runs_family')}, load_s={head.get('load_s')}, "
                f"render_s={head.get('render_s')}, image={img.get('size')} std={img.get('std')}, "
                f"error={str(head.get('probe_error') or head.get('select_error') or '')[:200]}")


def table(obs: dict) -> str:
    rows = ["| state | requested | build route | predict | select | installed (repo, tag, asset) | marker "
            "| download s | load s | render s | image |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name)
        if not o:
            continue
        rec = o.get("install_record") or {}
        img = o.get("image") or {}
        sel = o.get("select_error") or o.get("active_engine")
        rows.append(
            f"| {name} | {o.get('image_install_accelerator')} | {o.get('image_build_accelerator', 'n/a')} "
            f"| {o.get('predict_engine') or str(o.get('predict_error'))[:80]} | {str(sel)[:120]} "
            f"| {o.get('installed_accelerator')} ({rec.get('repo')}, {rec.get('tag')}, {rec.get('asset')}) "
            f"| {o.get('binary_runs_family')} | {o.get('download_s')} | {o.get('load_s')} | {o.get('render_s')} "
            f"| {img.get('size')} std {round(float(img['std']), 1) if img.get('std') is not None else None} |")
    for name in ("base", "head"):
        o = obs.get(name) or {}
        if o.get("windows_hip_missing_dlls") is not None:
            rows.append(f"\n{name}: Windows HIP SDK missing DLLs = {o.get('windows_hip_missing_dlls')}, "
                        f"ROCm build skipped = {o.get('windows_rocm_build_skipped')}")
        if o.get("log_mirror_vulkan"):
            rows.append(f"\n{name} log: " + " / ".join(f"`{x[:200]}`" for x in o["log_mirror_vulkan"][:4]))
        if o.get("probe_error"):
            rows.append(f"\n{name} error: `{str(o['probe_error'])[:300]}`")
    return "\n".join(rows)
