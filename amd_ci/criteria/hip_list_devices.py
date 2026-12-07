#!/usr/bin/env python3
"""Criteria (unslothai/unsloth#22115): a real Windows ROCm prebuilt's --list-devices rows parse.

Pairs with probes/hip_list_devices_probe.py. Base has no HIP inventory parser (the chat-only
ROCm host stays unsized). Head is fixed when every ROCm row the real binary prints matches the
id and memory patterns, the gfx1151 APU is skipped (its pool is host RAM), and the same row
under a discrete name yields one sized card.
"""

from __future__ import annotations

TITLE = "Windows ROCm llama-server --list-devices through the HIP inventory parser"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "discrete_gpu", "integrated_gpu", "multi_gpu"]


def _states(obs: dict):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _rocm_rows(state: dict) -> list:
    return [r for r in (state.get("rows") or []) if str(r[0]).startswith("ROCm")]


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    states = _states(obs)
    return [
        ("every state ran the real binary", all(v.get("list_rc") == 0 for v in states.values()),
         ", ".join(f"{n}: rc={v.get('list_rc')} exe={v.get('exe')}" for n, v in states.items())),
        ("the binary listed a ROCm device", all(_rocm_rows(v) for v in states.values()),
         ", ".join(f"{n}: {_rocm_rows(v)}" for n, v in states.items())),
        ("the bundle ships ggml-hip", all(any("ggml-hip" in x for x in v.get("ggml_libs") or []) for v in states.values()),
         ", ".join(f"{n}: {v.get('ggml_libs')}" for n, v in states.items())),
    ]


def table(obs: dict) -> str:
    rows = ["| state | api | rows | inventory | APU skipped | discrete-name sim |", "|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        rows.append(f"| {n} | {v.get('api_present')} | {v.get('rows')} | {v.get('inventory')} | "
                    f"{v.get('apu_skipped')} | {v.get('simulated_discrete_inventory')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return not base.get("api_present") and bool(_rocm_rows(base))


def head_is_fixed(head: dict) -> bool:
    rocm = _rocm_rows(head)
    sim = head.get("simulated_discrete_inventory") or []
    return (bool(head.get("api_present")) and bool(rocm)
            and head.get("inventory") == []
            and len(head.get("apu_skipped") or []) == len(rocm)
            and len(sim) == len(rocm)
            and all(r["total_mib"] > 0 and 0 <= r["free_mib"] <= r["total_mib"] for r in sim))
