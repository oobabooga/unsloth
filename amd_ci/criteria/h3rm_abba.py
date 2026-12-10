#!/usr/bin/env python3
"""Criteria for probes/h3rm_probe.py --abba: MiniMax-H3-Image Auto, one untimed warm-up process, then base (A) and head
(B) fresh processes in ABBA order inside the head state. Diagnostic: the table carries steady s/step per process; the
speed and pixel verdicts are made offline from the downloaded arms."""

from __future__ import annotations

import os

TITLE = "gfx1151: MiniMax-H3-Image Auto, H3 row-mod + heads-major copy on ROCm, warm-up + ABBA (diagnostic)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]


def _arms(o: dict) -> list:
    return [a for a in (o or {}).get("arms") or [] if a.get("arm") != "kcheck"]


def _tree(a: dict) -> str:
    m = str(a.get("module") or "").replace("\\", "/")
    return "base" if "/states/base/" in m else "head" if "/states/head/" in m else "?"


def gates(obs: dict) -> list:
    arms = _arms(obs.get("head") or {})
    timed = [a for a in arms if a.get("side") in ("base", "head")]
    ok = [a for a in timed if a.get("verdict") == "ok"]
    trees = all(_tree(a) == a.get("side") for a in timed)
    return [("every timed process ran", bool(timed) and len(ok) == len(timed), f"{len(ok)} of {len(timed)}"),
            ("each side imported its own tree", bool(timed) and trees, str([(a.get('side'), _tree(a)) for a in timed]))]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (judged offline)"


def table(obs: dict) -> str:
    L = ["| # | side | tree | load s | s/img | steady ms/step | rowmod |", "|---|---|---|---|---|---|---|"]
    for a in _arms(obs.get("head") or {}):
        g = a.get("gens") or []
        L.append(f"| {a.get('i')} | {a.get('side')} | {_tree(a)} | {a.get('load_s')} | {[x.get('s_per_image') for x in g]} | "
                 f"{[x.get('steady_ms_from2') for x in g]} | {(a.get('rowmod') or {}).get('stats')} |")
    return "\n".join(L)
