#!/usr/bin/env python3
"""Criteria: the Desktop pinned frame's glass no longer re-blurs every frame while a reply is pending (#24446, #24513).

Defect: with the frame's live backdrop-filter, the browser's CPU while waiting is a multiple of Solid's, because
the spinner makes it re-blur the whole window each frame. Fixed: the frame costs about what Solid costs and the
still copy engaged on every repetition. Solid is each state's own control, so host speed and co-tenancy cancel.
"""

from __future__ import annotations

TITLE = "Desktop frame glass CPU while a reply is pending, against Solid"
MODE = "differential"
NEEDS = ["gpu", "windows"]
FRAME = "frame_liquid3d"


def _cfg(state: dict, name: str) -> dict:
    return (state.get("configs") or {}).get(name) or {}


def _ratio(state: dict) -> float | None:
    f, s = _cfg(state, FRAME).get("wait_cpu_median"), _cfg(state, "solid").get("wait_cpu_median")
    if f is None or not s:
        return None
    return f / s


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, st in obs.items():
        if name.startswith("_"):
            continue
        out.append((f"{name}: Studio installed from its checkout", st.get("install_rc") == 0 and bool(st.get("frontend_built_from_checkout")),
                    f"rc={st.get('install_rc')} dist={st.get('frontend_built_from_checkout')} {st.get('error', '')}"))
        for cfg in ("solid", FRAME):
            c = _cfg(st, cfg)
            ok = len(c.get("wait_cpu") or []) >= 2 and all(c.get("waiting") or [False])
            out.append((f"{name}: {cfg} measured while the reply was pending", ok,
                        f"reps={len(c.get('wait_cpu') or [])} waiting={c.get('waiting')} errors={c.get('errors')}"))
    return out


def table(obs: dict) -> str:
    rows = ["| state | config | wait CPU % (median) | idle CPU % | still copy engaged | reps |", "|---|---|---|---|---|---|"]
    for name, st in obs.items():
        if name.startswith("_"):
            continue
        for cfg, c in sorted((st.get("configs") or {}).items()):
            rows.append(f"| {name} | {cfg} | {c.get('wait_cpu_median')} | {c.get('idle_cpu_median')} | {c.get('static')} | {c.get('wait_cpu')} |")
        rows.append(f"| {name} | frame / solid | {(_ratio(st) or 0):.2f}x | | | |")
    return "\n".join(rows)


def base_shows_defect(base: dict) -> bool:
    r = _ratio(base)
    return r is not None and r >= 2.0


def head_is_fixed(head: dict) -> bool:
    r = _ratio(head)
    return r is not None and r <= 1.5 and all(_cfg(head, FRAME).get("static") or [False])


def state_is_fixed(name: str, state: dict):
    return head_is_fixed(state)
