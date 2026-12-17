#!/usr/bin/env python3
"""Criteria: the installer probes never launch the venv's hipInfo.exe (Smart App Control blocks it),
and the driver-only lookup still names this host's arch (gfx1151) from real WMI."""

from __future__ import annotations

TITLE = "Installer probes skip the venv hipInfo.exe (#23694)"
MODE = "differential"
NEEDS = ["windows", "smart_app_control"]


def _states(obs):
    return {n: v for n, v in obs.items() if not n.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    st = _states(obs)
    ran = all(isinstance(v.get(k), dict) and "error" not in v[k] for v in st.values() for k in ("prebuilt", "stack"))
    errs = "; ".join(f"{n}.{k}: {v[k].get('error')}" for n, v in st.items() for k in ("prebuilt", "stack")
                     if isinstance(v.get(k), dict) and v[k].get("error"))
    windows = all(v.get("os") == "nt" for v in st.values())
    planted = all(v.get("which_hipinfo") and v["which_hipinfo"].lower().endswith("hipinfo.exe") for v in st.values())
    return [
        ("ran on Windows", windows, ""),
        ("planted venv hipInfo.exe is first on PATH", planted,
         ", ".join(f"{n}={v.get('which_hipinfo')}" for n, v in st.items())),
        ("both probes completed in every state", ran, errs),
    ]


def table(obs: dict) -> str:
    rows = ["| state | probe | ran venv hipInfo | gfx | launched |", "|---|---|---|---|---|"]
    for n, v in _states(obs).items():
        for k in ("prebuilt", "stack"):
            e = v.get(k) or {}
            rows.append(f"| {n} | {k} | {e.get('ran_venv_hipinfo')} | {e.get('gfx')} | "
                        f"{', '.join(e.get('launched') or [])[:300]} |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    return any((base.get(k) or {}).get("ran_venv_hipinfo") for k in ("prebuilt", "stack"))


def head_is_fixed(head: dict) -> bool:
    p, s = head.get("prebuilt") or {}, head.get("stack") or {}
    return (not p.get("ran_venv_hipinfo") and not s.get("ran_venv_hipinfo")
            and p.get("gfx") == "gfx1151" and s.get("gfx") == "gfx1151")
