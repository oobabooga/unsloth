#!/usr/bin/env python3
"""Criteria for probes/mxc_ladder_probe.py: informational. Reports which MXC release each state's Studio
installer chose on this Windows box and whether Studio's live sandbox probe passed with it."""

from __future__ import annotations

TITLE = "Studio MXC (High sandbox) install + live probe, base versus head"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["windows"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _studio(o: dict) -> dict:
    return ((o or {}).get("arms") or {}).get("studio") or {}


def _ok(o: dict) -> bool:
    return bool((_studio(o).get("live:python") or {}).get("ok"))


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: ran on Windows", o.get("platform") == "win32", str(o.get("platform"))))
        out.append((f"{name}: ladder report written", "arms" in o, str(o.get("error") or "ok")))
        out.append((f"{name}: studio arm ran", "installer_exit" in _studio(o), str(_studio(o).get("fatal", ""))[-200:]))
    return out


def table(obs: dict) -> str:
    rows = ["| state | installer exit | MXC chosen | live python | setup plan |", "|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        s = _studio(o)
        live = s.get("live:python") or {}
        rows.append(f"| {name} | {s.get('installer_exit')} | {s.get('selected_pin')} | "
                    f"{live.get('ok')} {str(live.get('reason'))[:120]} | {str((s.get('setup_plan') or {}).get('reason'))[:120]} |")
    lines = []
    for name, o in _states(obs).items():
        lines += [f"    {line}" for line in o.get("summary") or []]
    return "\n".join(rows) + ("\n\n" + "\n".join(lines) if lines else "")


def base_shows_defect(base: dict) -> bool:
    return not _ok(base)


def head_is_fixed(head: dict) -> bool:
    return _ok(head)
