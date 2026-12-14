#!/usr/bin/env python3
"""Criteria: a uv store whose python.exe was deleted. Base stays broken, head resolves a working interpreter."""
from __future__ import annotations

TITLE = "Resolve-UvManagedPython on a uv-managed CPython whose python.exe is gone (real uv 0.13.5)"
MODE = "differential"
NEEDS = ["windows"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for n, v in _states(obs).items():
        out.append((f"{n}: managed CPython installed", (v.get("install") or {}).get("rc") == 0, (v.get("install") or {}).get("err", "")[-200:]))
        out.append((f"{n}: python.exe deleted", bool(v.get("deleted")), ", ".join(v.get("deleted") or [])))
        out.append((f"{n}: uv find fails on the broken store", (v.get("find_before") or {}).get("rc", 0) != 0, (v.get("find_before") or {}).get("err", "")[-200:]))
        out.append((f"{n}: no probe error", not v.get("error"), v.get("error", "")))
    return out


def table(obs: dict) -> str:
    rows = ["| state | uv | plain install rc | resolved path | interpreter runs | find after rc |", "|---|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        rows.append(f"| {n} | {v.get('uv_version')} | {(v.get('plain_reinstall') or {}).get('rc')} | {v.get('resolved_path')} | {v.get('interpreter_runs')} | {(v.get('find_after') or {}).get('rc')} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return not base.get("interpreter_runs") and (base.get("find_after") or {}).get("rc", 0) != 0


def head_is_fixed(head: dict) -> bool:
    return bool(head.get("interpreter_runs")) and (head.get("find_after") or {}).get("rc") == 0
