#!/usr/bin/env python3
"""Criteria: on a gfx1151 APU (unified memory) the Qwen4 new-head depth must stay at base's 2."""

from __future__ import annotations

TITLE = "Qwen4 MTP default depth on gfx1151, base versus head"
MODE = "regression"
NEEDS = ["gpu"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for n, v in _states(obs).items():
        out.append((f"{n} probe ran", "depth" in v, v.get("error") or f"depth={v.get('depth')}"))
        out.append((f"{n} sees the GPU", bool(v.get("torch_gpu")) and bool(v.get("has_gpu")),
                    f"torch={v.get('torch_gpu')} studio={v.get('has_gpu')} arch={v.get('arch')}"))
    head = obs.get("head") or {}
    out.append(("head names the APU unified", head.get("family") == "unified", f"family={head.get('family')}"))
    return out


def head_is_worse(obs: dict) -> bool:
    b, h = (obs.get("base") or {}).get("depth"), (obs.get("head") or {}).get("depth")
    return b != h


def table(obs: dict) -> str:
    rows = ["| state | depth | family | new head applies | arch | hip |", "|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        rows.append(f"| {n} | {v.get('depth')} | {v.get('family', '-')} | {v.get('new_head_applies')} | "
                    f"{v.get('arch')} | {v.get('hip')} |")
    return "\n".join(rows)
