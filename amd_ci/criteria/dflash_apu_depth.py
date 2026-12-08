#!/usr/bin/env python3
"""Criteria: on a real Strix Halo (ROCm), the base drafts DFlash2 at 5 (the RTX Spark depth) and the
head drafts 3, while the MTP backend key stays "unified" in both (MTP rules unchanged)."""

from __future__ import annotations

TITLE = "DFlash2 default draft depth on gfx1151 ROCm, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def _env(o: dict) -> list[str]:
    if not o or o.get("_missing_output") or o.get("_parse_error"):
        return ["probe wrote no usable JSON"]
    out = []
    if o.get("torch_error"):
        out.append(o["torch_error"])
    if not o.get("hip"):
        out.append("torch is not a ROCm build")
    if "gfx1151" not in str(o.get("arch") or ""):
        out.append(f"arch {o.get('arch')!r} is not gfx1151")
    if o.get("backend_error"):
        out.append(o["backend_error"])
    if not o.get("amd_apu"):
        out.append("Studio did not detect the APU (_amd_apu_wants_unified_memory False)")
    if o.get("mtp_backend") != "unified":
        out.append(f"_mtp_draft_gpu_backend = {o.get('mtp_backend')!r}, not 'unified'")
    return out


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, v in obs.items():
        if name.startswith("_"):
            continue
        p = _env(v)
        out.append((f"{name}: real gfx1151 ROCm APU detected, MTP key 'unified'", not p, "; ".join(p)))
    return out


def table(obs: dict) -> str:
    rows = ["| state | arch | unified ids | mtp key | dflash key | depth | depth spilled |", "|---|---|---|---|---|---|---|"]
    for n, v in obs.items():
        if n.startswith("_"):
            continue
        rows.append(f"| {n} | {v.get('arch')} | {v.get('rocm_unified_ids')} | {v.get('mtp_backend')} | "
                    f"{v.get('dflash_backend', '-')} | {v.get('depth')} | {v.get('depth_spilled')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return not _env(base) and base.get("depth") == 5


def head_is_fixed(head: dict) -> bool:
    return not _env(head) and head.get("depth") == 3 and head.get("depth_spilled") == 3 \
        and head.get("dflash_backend") == "apu"
