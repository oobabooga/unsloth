#!/usr/bin/env python3
"""Criteria for probes/rocm_auto_select_probe.py. On an APU (gfx1151) Automatic placement must stay on one card at
head as at base: the APU's memory is the host pool, so a selection spreading over it is a regression. Gated on the
host actually showing two devices (spoofed) and the card classifying as integrated, else the check proves nothing."""

from __future__ import annotations

TITLE = "ROCm Automatic multi-card selection on an APU, base versus head"
MODE = "regression"
NEEDS = ["gpu", "multi_gpu"]


def _states(obs: dict) -> dict:
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name, o in _states(obs).items():
        d = (o.get("cases") or {}).get("default") or {}
        out.append((f"{name}: default case ran", not d.get("error"), str(d.get("error"))[:200]))
        out.append((f"{name}: ROCm torch", bool(d.get("torch_hip")), str(d.get("torch_hip"))))
        out.append((f"{name}: Studio sees ROCm", bool(d.get("is_rocm")), str(d.get("is_rocm"))))
        out.append((f"{name}: two devices visible", (d.get("device_count") or 0) >= 2, str(d.get("device_count"))))
        integ = d.get("integrated") or []
        out.append((f"{name}: cuda:0 classified integrated", bool(integ) and integ[0] is True, str(integ)))
    return out


def table(obs: dict) -> str:
    states = _states(obs)
    rows = ["| state | case | devices | integrated | selection | reason | card0 room MiB | error |",
            "|---|---|---|---|---|---|---|---|"]
    for name, o in states.items():
        for case, c in (o.get("cases") or {}).items():
            rows.append(f"| {name} | {case} | {c.get('device_count')} | {c.get('integrated')} | {c.get('selection')} | "
                        f"{(c.get('reason') or '')[:120]} | {c.get('card0_room_mib')} | {str(c.get('error') or '')[:80]} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    bad = []
    for case, h in (head.get("cases") or {}).items():
        b = (base.get("cases") or {}).get(case) or {}
        if h.get("selection") is not None and b.get("selection") is None:
            bad.append(f"{case}: head selects {h['selection']} on an APU where base kept one card")
        if h.get("error") and not b.get("error"):
            bad.append(f"{case}: head errors: {str(h['error'])[-200:]}")
    if bad:
        return True, "; ".join(bad)
    return False, "Automatic stays on one card on the APU at head as at base"
