#!/usr/bin/env python3
"""Criteria for probes/rdna_race_cost_probe.py: a measurement (head tree only) of the RDNA int8 tile race's cost on
Studio's first Qwen-Image-2.1 render. Gates prove the native RDNA W8A8 path ran and that the race ran in the race-on
case-a arms and not in the off arms; nothing is judged between states."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: RDNA int8 tile race cost on the first Qwen-Image-2.1 render (timing, exclusive GPU)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]


def _runs(head: dict, prefix: str) -> list:
    return [r for k, r in sorted((head.get("runs") or {}).items()) if k.startswith(prefix)]


def gates(obs: dict) -> list:
    head = obs.get("head") or {}
    runs = head.get("runs") or {}
    bad = [k for k, r in runs.items() if not r.get("ok")]
    on_a = _runs(head, "a_on")
    off = _runs(head, "a_off") + _runs(head, "b_off")
    return [("probe finished", head.get("verdict") == "ok", str(head.get("verdict"))[:200]),
            ("every process ok", not bad and len(runs) >= 3, ",".join(bad) or str(len(runs))),
            ("native RDNA int8 path ran", all((r.get("report") or {}).get("today_calls", 0)
                                              + (r.get("report") or {}).get("tile_calls", 0) > 0
                                              for r in runs.values()), ""),
            ("race ran in case-a on arms", bool(on_a) and all((r.get("report") or {}).get("races", 0) > 0
                                                             for r in on_a), ""),
            ("no race in off arms", all((r.get("report") or {}).get("races", 0) == 0 and not r.get("decides")
                                        for r in off), "")]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (head tree)"


def _med(v: list) -> str:
    v = [x for x in v if isinstance(x, (int, float))]
    if not v:
        return "-"
    return f"{statistics.median(v):.2f} [{min(v):.2f}-{max(v):.2f}]"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    L = ["| arm | n | load s | render1 s | render2 s | 1328 s | race s (r1) | race s (1328) | races |",
         "|---|---|---|---|---|---|---|---|---|"]
    for p in ("a_off", "a_on", "b_off", "b_on"):
        rs = _runs(head, p)

        def col(i, f):
            return [r["renders"][i][f] for r in rs if len(r.get("renders") or []) > i]
        L.append(f"| {p} | {len(rs)} | {_med([r.get('load_s') for r in rs])} | {_med(col(0, 'wall_s'))} | "
                 f"{_med(col(1, 'wall_s'))} | {_med(col(2, 'wall_s'))} | {_med(col(0, 'race_s'))} | "
                 f"{_med(col(2, 'race_s'))} | {[(r.get('report') or {}).get('races') for r in rs]} |")
    return "\n".join(L)
