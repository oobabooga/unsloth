#!/usr/bin/env python3
"""Criteria for probes/winograd_rocm_probe.py: on a ROCm wheel whose torch.version.hip is unset, base routes the
real bf16 conv3d onto the CUDA Winograd kernel (eligible True, race not skipped as ROCm); head refuses both."""

from __future__ import annotations

TITLE = "VAE Winograd ROCm gate on a real gfx1151 card, base versus head"
MODE = "differential"
NEEDS = ["gpu"]
ROCM_SKIP = "ROCm has its own conv3d router"


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran", not o.get("error"), str(o.get("error") or o.get("module_file"))))
        out.append((f"{name}: real GPU visible", bool(o.get("cuda_available")), str(o.get("arch"))))
        out.append((f"{name}: wheel carries the rocm tag", "rocm" in str(o.get("torch_version", "")).lower(),
                    str(o.get("torch_version"))))
        out.append((f"{name}: tensors are channels-last", (o.get("as_shipped") or {}).get("x_stride1") == 1,
                    str((o.get("as_shipped") or {}).get("x_stride1"))))
        # Shipped wheel sets version.hip on every state: both must refuse, or the gate itself regressed.
        shipped = o.get("as_shipped") or {}
        out.append((f"{name}: shipped wheel (hip={o.get('version_hip')}) refused",
                    not shipped.get("eligible") and shipped.get("race_skip") == ROCM_SKIP, str(shipped)))
    return out


def table(obs: dict) -> str:
    rows = ["| state | torch | version.hip | shipped: eligible / race | hip unset: eligible / race |",
            "|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        s, u = o.get("as_shipped") or {}, o.get("hip_unset") or {}
        rows.append(f"| {name} | {o.get('torch_version')} | {o.get('version_hip')} | "
                    f"{s.get('eligible')} / {s.get('race_skip')} | {u.get('eligible')} / {u.get('race_skip')} |")
    return "\n".join(rows)


def _routed(o: dict) -> bool:
    u = o.get("hip_unset") or {}
    return bool(u.get("eligible")) or u.get("race_skip") != ROCM_SKIP


def base_shows_defect(base: dict) -> bool:
    return _routed(base)


def head_is_fixed(head: dict) -> bool:
    u = head.get("hip_unset") or {}
    return "hip_unset" in head and not u.get("eligible") and u.get("race_skip") == ROCM_SKIP
