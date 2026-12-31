#!/usr/bin/env python3
"""Base refuses on the torch card's free memory; head loads on the Vulkan card."""

from __future__ import annotations

TITLE = "audio.cpp on an AMD Vulkan card while torch reports a nearly full NVIDIA card"
MODE = "differential"
NEEDS = ["gpu", "nvidia", "multi_gpu"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for name, v in _states(obs).items():
        rows = v.get("vulkan_rows") or []
        out += [
            (f"{name}: probe ran", not v.get("error"), (v.get("error") or "")[-300:]),
            (f"{name}: torch reports a CUDA NVIDIA card",
             v.get("torch_device") == "cuda" and v.get("is_rocm") is False, str(v.get("is_rocm"))),
            (f"{name}: audio.cpp runs Vulkan on a real AMD row",
             v.get("backend") == "vulkan" and bool(rows) and any(n in rows[0][1].upper() for n in ("AMD", "RADEON")), str(rows)),
        ]
    return out


def table(obs):
    lines = ["| state | estimate GB | preflight | loaded | entry |", "|---|---|---|---|---|"]
    for name, v in _states(obs).items():
        lines.append(f"| {name} | {v.get('estimate_gb')} | "
                     f"{v.get('preflight') or v.get('preflight_refused')} | {v.get('loaded')} | {v.get('entry')} |")
    return "\n".join(lines)


def base_shows_defect(base):
    refused = base.get("preflight_refused") or {}
    return refused.get("status") == 400 and "No single GPU" in str(refused.get("detail"))


def head_is_fixed(head):
    entry = head.get("entry") or {}
    return head.get("loaded") is True and not entry.get("audio_cpu") and not entry.get("audio_device_fallback")
