#!/usr/bin/env python3
"""Criteria: a large diff is drawn only where it is in view, and a long chat streams no slower."""
from __future__ import annotations

import statistics

TITLE = "Large diffs and long chats in the browser, base against head"
MODE = "differential"
NEEDS = ["gpu"]
FILE = "file_4800"
KEYS = ["layout_ms", "idle_nodes", "after_heap_mb", "idle_gpu_process_mib", "after_gpu_process_mib", "after_cc/tile_memory",
        "scroll_p95", "scroll_max", "scroll_layout_ms", "scroll_recalcstyle_ms", "scroll_script_ms"]


def _diff(state: dict, name: str = FILE) -> dict:
    return (state.get("diff") or {}).get(name) or {}


def _panel(state: dict) -> dict:
    return {(r["area"], r["view"]): statistics.median(r["main_ms"]) for r in state.get("panel") or []}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, st in obs.items():
        if name.startswith("_"):
            continue
        out.append((f"{name}: frontend built", st.get("build_rc") == 0 and st.get("page_rc") == 0, f"{st.get('npm_rc')} {st.get('build_rc')} {st.get('page_rc')} {st.get('error', '')}"))
        out.append((f"{name}: diff measured", bool(_diff(st).get("idle_nodes")) and not _diff(st).get("errors"), str(_diff(st).get("error") or _diff(st).get("renderer"))[-300:]))
        out.append((f"{name}: chat measured", ("stream", "closed") in _panel(st), f"rc={st.get('panel_rc')}"))
    return out


def table(obs: dict) -> str:
    states = [n for n in obs if not n.startswith("_")]
    rows = ["| measure | " + " | ".join(states) + " |", "|---" * (len(states) + 1) + "|"]
    rows.append("| renderer | " + " | ".join(str(_diff(obs[s]).get("renderer")) for s in states) + " |")
    for case in ("file_4800", "file_4800_hidpi", "files_40_hidpi"):
        for key in KEYS:
            rows.append(f"| {case} {key} | " + " | ".join(str(_diff(obs[s], case).get(key)) for s in states) + " |")
    cells = {s: _panel(obs[s]) for s in states}
    for key in sorted({k for c in cells.values() for k in c}):
        rows.append(f"| chat {key[0]}, {key[1]} (main ms) | " + " | ".join(str(cells[s].get(key)) for s in states) + " |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return (_diff(base).get("idle_nodes") or 0) > 50_000


def head_is_fixed(head: dict) -> bool:
    return 0 < (_diff(head).get("idle_nodes") or 0) < 15_000


def state_is_fixed(name: str, state: dict):
    return head_is_fixed(state)
