#!/usr/bin/env python3
"""Criteria: does the head give MiniMax-H3 video a native int8 route on gfx1151 that the base refuses?

MODE differential (differential.py makes a base that does not refuse VOID, never a pass).
  base shows the defect: the pinned int8 cell (tag h3v_i8_*, transformer_quant "int8") is not ok and its error or
                         reason carries HTTP 409 (POST /video/load refused on ROCm). Any other failure is not the
                         defect (a download / install break would otherwise read as "base refuses").
  head is fixed:         every selected h3v_i8_* cell is ok, unflagged, rendered >= 1 clip, and Studio's status reports
                         transformer_quant int8 when it reports one (a silent bf16 / GGUF fallback is not the route).
Per-state selection is by design (--state-only): the base runs one int8 cell only (proves the 409 in seconds),
the head also runs the GGUF Q8_0 arm for the same-job comparison, so the common "same cells" / "head subset of
base" / "base rendered a cell" gates are replaced by "base selected an int8 cell" and "head selected an int8 cell".
GGUF cells are reported in the table, never judged (they measure the existing route).

Pairs with amd/diffusion_probe.py and specs/h3v_rdna_int8_{smoke,full}.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import criteria_common as CC  # noqa: E402

TITLE = "MiniMax-H3 video on gfx1151: native int8 route (base refuses with 409, head renders)"
MODE = "differential"
NEEDS = CC.NEEDS
INT8_PREFIX = "h3v_i8_"
_REPLACED = ("same cells selected", "head cells are a subset", "base rendered at least one cell")


def _int8_cells(o: dict) -> dict:
    return {t: c for t, c in CC.cells(o).items() if t.startswith(INT8_PREFIX)}


def gates(obs: dict) -> list:
    out = [g for g in CC.host_gates(obs) if not g[0].startswith(_REPLACED)]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        if not CC.measured(o):
            continue
        sel = (o.get("spec") or {}).get("selected") or []
        mine = [t for t in sel if t.startswith(INT8_PREFIX)]
        out.append((f"{name} selected an int8 cell", bool(mine), f"selected: {sel}"))
    return out


def base_shows_defect(base: dict):
    cells = _int8_cells(base)
    if not cells:
        return False, "no h3v_i8_* cell at base"
    hits = []
    for tag, c in cells.items():
        text = f"{c.get('error') or ''} {c.get('reason') or ''}"
        if not CC.ok(c) and "409" in text:
            hits.append(f"{tag}: {c.get('verdict')} {text.strip()[:200]}")
    return bool(hits), "; ".join(hits) or "; ".join(f"{t}: {c.get('verdict')} {(c.get('error') or c.get('reason') or '')[:160]}"
                                                     for t, c in cells.items())


def head_is_fixed(head: dict):
    if head.get("skipped_state"):
        return True, "not measured (skipped state)"
    cells = _int8_cells(head)
    if not cells:
        return False, "no h3v_i8_* cell at head"
    bad = []
    for tag, c in cells.items():
        tq = (c.get("status") or {}).get("transformer_quant")
        if not CC.ok(c):
            bad.append(f"{tag}: {c.get('verdict')} {(c.get('error') or c.get('reason') or '')[:200]}")
        elif CC.bad_flags(c):
            bad.append(f"{tag}: flags {sorted(CC.bad_flags(c))}")
        elif not c.get("walls"):
            bad.append(f"{tag}: no rendered clip")
        elif tq is not None and "int8" not in str(tq).lower():
            bad.append(f"{tag}: Studio reports transformer_quant {tq!r}, not int8")
    if bad:
        return False, "; ".join(bad)
    return True, "; ".join(f"{t}: ok, s/clip {c.get('walls')}, transformer_quant "
                           f"{(c.get('status') or {}).get('transformer_quant')}" for t, c in cells.items())


def table(obs: dict) -> str:
    lines = [CC.side_by_side(obs), ""]
    for name, o in CC.states(obs).items():
        if not CC.measured(o):
            continue
        shown, why_s = base_shows_defect(o)
        fixed, why_f = head_is_fixed(o)
        lines.append(f"- {name}: refuses int8 (409) = {bool(shown)} ({why_s}); int8 renders = {bool(fixed)} ({why_f})")
    return "\n".join(lines)
