#!/usr/bin/env python3
"""Criteria for probes/mxc_select_probe.py: informational. Which MXC release each state's Studio installer
picked on this Windows box, its install time, the probe tier and the Windows sandbox suite counts."""

from __future__ import annotations

TITLE = "Studio MXC native Windows tests (Win32k, PowerShell) with diagnostics, base versus head"
MODE = "differential"
DIAGNOSTIC = True
NEEDS = ["windows"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: ran on Windows", o.get("platform") == "win32", str(o.get("platform"))))
        out.append((f"{name}: report written", "installer" in o, str(o.get("error") or "ok")[-300:]))
    return out


def table(obs: dict) -> str:
    rows = ["| state | Windows | API set | selected | install s | packages | probe tier | live suites |",
            "|---|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        h = o.get("host") or {}
        inst = o.get("installer") or {}
        live = o.get("live_tests") or {}
        rows.append(
            f"| {name} | {h.get('CurrentBuild')}.{h.get('UBR')} {h.get('machine')} | "
            f"{(o.get('facts') or {}).get('api_set_present')} | {(o.get('selected') or {}).get('pin')} | "
            f"{inst.get('seconds')} | {inst.get('packages_installed')} | {o.get('probe_tier')} | "
            f"{live.get('passed')}p/{live.get('failed')}f/{live.get('skipped')}s live {live.get('live_passed')} |")
    for name, o in _states(obs).items():
        live = o.get("live_tests") or {}
        rows.append("")
        rows.append(f"{name} failures: {', '.join(n.split('::')[-1] for n in live.get('failures') or []) or 'none'}")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return True  # informational: no defect to reproduce


def head_is_fixed(head: dict) -> bool:
    return "installer" in head and (head.get("installer") or {}).get("exit") == 0
