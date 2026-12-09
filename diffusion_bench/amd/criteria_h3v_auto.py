#!/usr/bin/env python3
"""Criteria: does Auto (transformer_quant unset) for MiniMax-H3 video on gfx1151 take the RDNA int8 route at head?

MODE differential.
  base shows the defect: the Auto cell (tag h3v_auto_*) did not engage the RDNA int8 route: it failed (any error),
                         or Studio's resolved transformer_quant reason does not name the RDNA Triton kernels.
  head is fixed:         every h3v_auto_* cell is ok, unflagged, rendered a clip, Studio reports transformer_quant
                         int8 and its resolved reason names the RDNA Triton kernels (a torchao int8 or bf16 Auto is not
                         the route).
Cells other than h3v_auto_* are reported, never judged. Pairs with specs/h3v_rdna_auto_*.json.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import criteria_common as CC  # noqa: E402

TITLE = "MiniMax-H3 video on gfx1151: Auto takes the RDNA int8 route"
MODE = "differential"
NEEDS = CC.NEEDS
PREFIX = "h3v_auto_"


def _cells(o: dict) -> dict:
    return {t: c for t, c in CC.cells(o).items() if t.startswith(PREFIX)}


def _tq(c: dict) -> tuple:
    st = c.get("status") or {}
    res = ((st.get("resolved") or {}).get("transformer_quant") or {})
    return st.get("transformer_quant"), str(res.get("reason") or "")


def gates(obs: dict) -> list:
    return CC.host_gates(obs)


def base_shows_defect(base: dict):
    cells = _cells(base)
    if not cells:
        return False, "no h3v_auto_* cell at base"
    out, hit = [], False
    for tag, c in cells.items():
        tq, why = _tq(c)
        if not CC.ok(c) or "RDNA" not in why:
            hit = True
        out.append(f"{tag}: {c.get('verdict')} transformer_quant={tq!r} ({why[:160] or (c.get('error') or '')[:160]})")
    return hit, "; ".join(out)


def head_is_fixed(head: dict):
    if head.get("skipped_state"):
        return True, "not measured (skipped state)"
    cells = _cells(head)
    if not cells:
        return False, "no h3v_auto_* cell at head"
    bad, good = [], []
    for tag, c in cells.items():
        tq, why = _tq(c)
        if not CC.ok(c):
            bad.append(f"{tag}: {c.get('verdict')} {(c.get('error') or c.get('reason') or '')[:200]}")
        elif CC.bad_flags(c):
            bad.append(f"{tag}: flags {sorted(CC.bad_flags(c))}")
        elif not c.get("walls"):
            bad.append(f"{tag}: no rendered clip")
        elif "int8" not in str(tq).lower() or "RDNA" not in why:
            bad.append(f"{tag}: Auto resolved transformer_quant {tq!r} ({why[:200]})")
        else:
            good.append(f"{tag}: ok, s/clip {c.get('walls')}, {why[:160]}")
    return (not bad), "; ".join(bad or good)


def table(obs: dict) -> str:
    lines = [CC.side_by_side(obs), ""]
    for name, o in CC.states(obs).items():
        if not CC.measured(o):
            continue
        for tag, c in _cells(o).items():
            tq, why = _tq(c)
            lines.append(f"- {name} {tag}: {c.get('verdict')} transformer_quant={tq!r}; {why[:240] or (c.get('error') or '')[:240]}")
    return "\n".join(lines)
