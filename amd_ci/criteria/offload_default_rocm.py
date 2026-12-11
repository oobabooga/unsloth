#!/usr/bin/env python3
"""Criteria for probes/offload_default_probe.py: on the real gfx1151 APU the unset offload default stays 0 at
base and head (and agrees with the page's unified_memory flag); on the same ROCm torch with a discrete card's
properties, base answers 0 (the defect) and head answers "auto"."""

from __future__ import annotations

TITLE = "Studio unset offload_layers default on ROCm: real APU stays Off, discrete card gets Auto"
MODE = "differential"
NEEDS = ["rocm", "gpu", "integrated_gpu", "discrete_gpu"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran", not o.get("error"), str(o.get("error") or "ok")))
        rocm = bool(o.get("torch_hip")) or "rocm" in str(o.get("torch_version", ""))
        out.append((f"{name}: ROCm torch", rocm, f"{o.get('torch_version')} hip={o.get('torch_hip')}"))
        arch = str((o.get("real_props") or {}).get("arch") or "")
        out.append((f"{name}: real card is gfx1151", arch.startswith("gfx1151"), arch))
        out.append((f"{name}: one GPU visible", o.get("device_count") == 1, str(o.get("device_count"))))
        out.append((f"{name}: real APU default stays Off", o.get("real_default") == 0, repr(o.get("real_default"))))
        sims = o.get("simulated_default") or {}
        out.append((f"{name}: simulated gfx1151 with flag 0 stays Off", sims.get("gfx1151_flag0") == 0,
                    repr(sims.get("gfx1151_flag0"))))
    return out


def table(obs: dict) -> str:
    rows = ["| state | torch | real card | page unified_memory | real default | gfx1201 sim | gfx942 sim | gfx1151 flag0 sim |",
            "|---|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        p = o.get("real_props") or {}
        s = o.get("simulated_default") or {}
        rows.append(f"| {name} | {o.get('torch_version')} | {p.get('name')} {p.get('arch')} int={p.get('is_integrated')} | "
                    f"{o.get('page_unified_memory')} | {o.get('real_default')!r} | {s.get('gfx1201')!r} | "
                    f"{s.get('gfx942')!r} | {s.get('gfx1151_flag0')!r} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    s = base.get("simulated_default") or {}
    return s.get("gfx1201") == 0 and s.get("gfx942") == 0


def head_is_fixed(head: dict) -> bool:
    s = head.get("simulated_default") or {}
    return (
        s.get("gfx1201") == "auto"
        and s.get("gfx942") == "auto"
        and s.get("gfx1151_flag0") == 0
        and head.get("real_default") == 0
    )
