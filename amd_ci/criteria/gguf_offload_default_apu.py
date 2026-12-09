#!/usr/bin/env python3
"""Criteria: on a gfx1151 APU (VRAM carved from host RAM) the packed GGUF auto offload default stays off.

Regression mode: head must not engage the default where base did not, also with the all-integrated
check forced off (then only the head's APU arch check can keep it off).
"""

from __future__ import annotations

TITLE = "Packed GGUF auto offload default on a ROCm APU"
MODE = "regression"
NEEDS = ["gpu", "rocm"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    st = _states(obs)
    out = []
    out.append(("every state read the device and decided",
                all("engaged" in v and "arch" in v for v in st.values()),
                "; ".join(f"{n}: {v.get('probe_error') or v.get('torch_error') or 'ok'}" for n, v in st.items())))
    out.append(("every state imported its own checkout",
                all(v.get("imports_checkout") for v in st.values()),
                ", ".join(f"{n}={v.get('unsloth_file')}" for n, v in st.items())))
    out.append(("device is a gfx1151 APU",
                all(str(v.get("arch") or "").split(":")[0] == "gfx1151" for v in st.values()),
                ", ".join(f"{n}={v.get('arch')}" for n, v in st.items())))
    out.append(("one HIP device and a load target",
                all(v.get("device_count") == 1 and v.get("load_device") is not None for v in st.values()),
                ", ".join(f"{n}={v.get('device_count')}/{v.get('load_device')}" for n, v in st.items())))
    return out


def table(obs: dict) -> str:
    rows = ["| state | arch | name | is_integrated | all-integrated check | APU check | free GiB | engaged | engaged, UMA check off |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        rows.append(f"| {n} | {v.get('arch')} | {v.get('name')} | {v.get('is_integrated')} | {v.get('uma_all_integrated')} | "
                    f"{v.get('rocm_unified_memory_device', 'n/a')} | {v.get('free_gib', 0):.1f} | {v.get('engaged')} | "
                    f"{v.get('engaged_uma_forced_off')} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    worse = bool(head.get("engaged")) or bool(head.get("engaged_uma_forced_off")) or head.get("rocm_unified_memory_device") is not True
    return worse, (f"engaged={head.get('engaged')} engaged_uma_forced_off={head.get('engaged_uma_forced_off')} "
                   f"apu_check={head.get('rocm_unified_memory_device')}")
