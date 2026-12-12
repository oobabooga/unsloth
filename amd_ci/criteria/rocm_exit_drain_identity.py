#!/usr/bin/env python3
"""Criteria (diagnostic): record torch.__version__ / torch.version.hip on the Windows ROCm venv and whether the exit drain engages."""

from __future__ import annotations

TITLE = "Windows ROCm torch build identity and exit drain engagement"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["gpu", "windows_rocm_wddm"]


def _states(obs: dict) -> dict:
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    s = _states(obs)
    return [
        ("torch imported in every state", all("torch_version" in v for v in s.values()),
         ", ".join(f"{k}={v.get('torch_version', v.get('torch_error'))}" for k, v in s.items())),
        ("drain helper reached in every state", all("drain_engages" in v for v in s.values()),
         ", ".join(f"{k}={v.get('drain_error', 'ok')}" for k, v in s.items())),
        ("runs on Windows", all(v.get("platform") == "win32" for v in s.values()), ""),
    ]


def table(obs: dict) -> str:
    rows = ["| state | torch.__version__ | torch.version.hip | cuda init | arch | drain engages | synced |",
            "|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        rows.append(f"| {n} | {v.get('torch_version')} | {v.get('version_hip')} | {v.get('cuda_initialized')} | "
                    f"{v.get('arch')} | {v.get('drain_engages')} | {v.get('drain_synced')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return base.get("drain_engages") is False and "rocm" in str(base.get("torch_version", "")).lower()


def head_is_fixed(head: dict) -> bool:
    return head.get("drain_engages") is True and head.get("drain_synced") is True
