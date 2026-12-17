#!/usr/bin/env python3
"""Criteria: informational timings of the Windows computer-use backend (issue 23940)."""

from __future__ import annotations

TITLE = "Windows computer use: backend call timings"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["nvidia"]


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    states = [v for n, v in obs.items() if not n.startswith("_")]
    ran = all(v.get("calls") for v in states)
    return [("every state ran the backend calls", ran, "" if ran else "a state recorded no calls")]


def table(obs: dict) -> str:
    rows = ["| state | call | seconds | hung | error |", "|---|---|---|---|---|"]
    for name, v in obs.items():
        if name.startswith("_"):
            continue
        rows.append(f"| {name} | session_id={v.get('session_id')} | | | {v.get('import_error', '')[:200]} |")
        for call, e in (v.get("calls") or {}).items():
            rows.append(f"| {name} | {call} | {e.get('s')} | {e.get('hung')} | {(e.get('error') or '')[:160]} |")
        if v.get("execute_screenshot_head"):
            rows.append(f"| {name} | screenshot result | | | {v['execute_screenshot_head'][:300]!r} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> bool:
    return False
