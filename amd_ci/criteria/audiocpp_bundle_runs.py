#!/usr/bin/env python3
"""Criteria: published audio.cpp bundles synthesize + transcribe on gfx1151 (Vulkan and CPU).

Diagnostic release QA: every state runs the same published bundles, so the verdict is whether
they run at all. The Vulkan run must name a Radeon / AMD device in the server log, else the
Vulkan backend did not engage and the run proves nothing about the GPU.
"""
from __future__ import annotations

TITLE = "audio.cpp published bundles on gfx1151 (Vulkan + CPU)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "integrated_gpu", "linux", "windows", "vulkan"]


def _states(obs: dict):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _passed(state: dict, backend: str) -> bool:
    res = ((state.get("runs") or {}).get(backend) or {}).get("results") or []
    return bool(res) and all(x.get("verdict") == "PASS" for x in res)


def _amd_device(state: dict) -> bool:
    res = ((state.get("runs") or {}).get("vulkan") or {}).get("results") or []
    text = " ".join(" ".join(x.get("log") or []) for x in res).lower()
    return any(k in text for k in ("radeon", "amd", "gfx1151", "8060s"))


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    st = _states(obs)
    return [
        ("every state ran both backends", bool(st) and all(set((v.get("runs") or {})) == {"vulkan", "cpu"} for v in st.values()),
         ", ".join(f"{n}: {sorted(v.get('runs') or {})}" for n, v in st.items())),
        ("Vulkan run named an AMD device", bool(st) and all(_amd_device(v) for v in st.values()),
         ", ".join(f"{n}={_amd_device(v)}" for n, v in st.items())),
    ]


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    lost = [b for b in ("vulkan", "cpu") if _passed(base, b) and not _passed(head, b)]
    got = {b: _passed(head, b) for b in ("vulkan", "cpu")}
    return bool(lost), f"head passes {got}" + (f"; lost {lost}" if lost else "")


def table(obs: dict) -> str:
    rows = ["| state | backend | asset | verdict | TTS s | transcript |", "|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for b, run in (v.get("runs") or {}).items():
            for x in run.get("results") or [{"asset": "-", "verdict": f"rc={run.get('rc')}"}]:
                rows.append(f"| {n} | {b} | {x.get('asset')} | {x.get('verdict')} | {x.get('tts_s')} | "
                            f"{(x.get('transcript') or '')[:60]} |")
    return "\n".join(rows)
