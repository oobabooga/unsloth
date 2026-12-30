#!/usr/bin/env python3
"""Criteria: does a buffer of the planned launch miss video memory (land in system RAM) on a 16 GB Radeon under Windows?
Defect at base: one does. Fixed at head: none does, and at least 256 MiB stay free. Counted by data/winmem.c, not timed."""
from __future__ import annotations

TITLE = "Qwen4-35B-A3B UD-Q4_K_M on a 16 GB Radeon (Windows memory rules): buffers in system RAM"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows", "discrete_gpu"]
FLOOR_MIB = 256


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def _arms(state):
    return state.get("arms") or {}


def gates(obs):
    st = _states(obs)
    arms = [(n, h, a) for n, v in st.items() for h, a in _arms(v).items()]
    return [
        ("every state ran", bool(st) and all(v.get("_probe_rc") == 0 and _arms(v) for v in st.values()),
         str({n: v.get("_probe_rc") for n, v in st.items()})),
        ("every server loaded and answered every prompt", bool(arms) and all(
            a.get("ready") and len(a["steps"]) == 10 and all(s.get("wrote") for s in a["steps"]) for _, _, a in arms),
         ", ".join(f"{n}/{h}: ready={a.get('ready')} answers={sum(bool(s.get('wrote')) for s in a['steps'])}"
                   for n, h, a in arms)),
        ("the memory count saw the ROCm buffers", bool(arms) and all((a.get("mem_events") or 0) > 20 for _, _, a in arms),
         ", ".join(f"{n}/{h}: {a.get('mem_events')}" for n, h, a in arms)),
        ("base has the old launch, head the new one", (st.get("base") or {}).get("launch") == "old" and all(
            v.get("launch") == "new" for n, v in st.items() if n != "base"), str({n: v.get("launch") for n, v in st.items()})),
    ]


def table(obs):
    rows = ["| state | held | step | read tok/s | write tok/s | in system RAM MiB | lowest left MiB |",
            "|---|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for h, a in _arms(v).items():
            for s in [{"step": "load", **(a.get("load") or {})}, *a["steps"]]:
                rows.append(f"| {n} ({v.get('launch')}) | {h} | {s['step']} | {s.get('read', '-')} | {s.get('write', '-')} "
                            f"| {s.get('sysram_mib')} | {s.get('lowest_left_mib')} |")
    return "\n".join(rows)


def base_shows_defect(base):
    arms = _arms(base)
    return bool(arms) and all((a.get("max_sysram_mib") or 0) >= 16 for a in arms.values())


def head_is_fixed(head):
    arms = _arms(head)
    return bool(arms) and all(a.get("max_sysram_mib") == 0 and (a.get("lowest_left_mib") or 0) >= FLOOR_MIB
                              for a in arms.values())
