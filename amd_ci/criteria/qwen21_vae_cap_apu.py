#!/usr/bin/env python3
"""Criteria: on a ROCm APU the Qwen-Image-2.1 decode tile cap stays the 32x32 floor at head (the 40x40 path is for
discrete 16 GB+ cards only)."""

from __future__ import annotations

TITLE = "Qwen-Image-2.1 ROCm decode tile cap on gfx1151 (APU), base versus head"
MODE = "regression"
NEEDS = ["gpu", "nvidia", "multi_gpu"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran", "error" not in o, str(o.get("error", "ok"))))
        out.append((f"{name}: ROCm gfx1151", "gfx1151" in str(o.get("arch")) and "rocm" in str(o.get("torch")),
                    f"{o.get('arch')} {o.get('torch')}"))
        out.append((f"{name}: classified integrated", o.get("integrated") is True, str(o.get("integrated"))))
    head = _states(obs).get("head") or {}
    out.append(("head carries the wide-tile code", bool(head.get("has_wide_tile_code")), str(head.get("has_wide_tile_code"))))
    return out


def table(obs: dict) -> str:
    rows = ["| state | integrated | platform cap | 1024^2 tiles | wide ok | free MiB |", "|---|---|---|---|---|---|"]
    for n, o in _states(obs).items():
        rows.append(f"| {n} | {o.get('integrated')} | {o.get('platform_cap')} | {o.get('tiles_1024')} | "
                    f"{o.get('wide_tile_ok', 'n/a')} | {o.get('free_mib', 0):.0f} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    worse = head.get("platform_cap") != 32 * 32 or head.get("tiles_1024") != [32, 32] or head.get("wide_tile_ok")
    return bool(worse), (f"base cap {base.get('platform_cap')} tiles {base.get('tiles_1024')}; head cap "
                         f"{head.get('platform_cap')} tiles {head.get('tiles_1024')} wide_ok {head.get('wide_tile_ok')}")
