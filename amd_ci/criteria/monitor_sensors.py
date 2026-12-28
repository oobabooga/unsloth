#!/usr/bin/env python3
"""Criteria: a card the vendor CLI misses, and a Vulkan-only card, get a plausible temperature."""

from __future__ import annotations

import json

TITLE = "Live monitor sensors without amd-smi and for Vulkan cards"
MODE = "differential"
NEEDS = ["gpu", "nvidia", "multi_gpu", "xpu", "mig"]


def _heat(state: dict, key: str) -> list:
    return [row.get("temperature_c") for row in state.get(key) or []]


def _plausible(state: dict, key: str) -> bool:
    values = _heat(state, key)
    return bool(values) and all(isinstance(v, (int, float)) and 10 < v < 110 for v in values)


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    states = {n: v for n, v in obs.items() if not n.startswith("_")}
    return [
        (f"{name} listed the card with and without amd-smi and as a Vulkan row",
         all(state.get(k) for k in ("without_smi", "vulkan")), json.dumps(state.get("errors"))[:600])
        for name, state in states.items()
    ]


def table(obs: dict) -> str:
    out = []
    for name, state in obs.items():
        if name.startswith("_"):
            continue
        keep = {k: state.get(k) for k in ("with_smi", "without_smi", "without_smi_again", "vulkan", "vulkan_again", "api_payload",
                                          "cpu_name", "disk", "psutil_disk_total", "disks", "network", "nics", "ms", "errors")}
        out.append(f"### {name}\n```json\n{json.dumps(keep, indent=1)}\n```")
    return "\n".join(out)


def base_shows_defect(base: dict) -> bool:
    return not any(v is not None for v in _heat(base, "without_smi") + _heat(base, "vulkan"))


def head_is_fixed(head: dict) -> bool:
    return _plausible(head, "without_smi") and _plausible(head, "vulkan")
