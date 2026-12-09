#!/usr/bin/env python3
"""Criteria: on gfx1151 the head's k/v wrapper installs, copies and outputs exactly as the base (PR 22475 only adds gfx1201)."""

from __future__ import annotations

TITLE = "gfx1151 contiguous k/v wrapper unchanged, base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]
EXPECT_ARCH = "gfx1151"


def problems(o: dict) -> list[str]:
    if not o:
        return ["no observation"]
    if o.get("_missing_output") or o.get("_parse_error"):
        return [f"probe wrote no usable JSON (rc {o.get('_probe_rc')})"]
    if o.get("error"):
        return [o["error"]]
    out = []
    if not o.get("hip"):
        out.append("not a ROCm torch")
    if EXPECT_ARCH not in str(o.get("arch") or ""):
        out.append(f"arch {o.get('arch')!r} is not {EXPECT_ARCH}")
    if not (o.get("installed") and o.get("wrapped")):
        out.append("wrapper not installed")
    if len(o.get("cells") or []) != 9:
        out.append("missing cells")
    elif not any(c["copies"] for c in o["cells"]):
        out.append("no cell copied k/v: the wrapper path never ran")
    return out


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        p = problems(obs.get(name) or {})
        out.append((f"{name}: wrapper installed on a visible {EXPECT_ARCH} and engaged", not p, "; ".join(p) or "ok"))
    return out


def table(obs: dict) -> str:
    rows = ["| state | arch | installed | copies per cell (heads x tokens) | output sha |", "|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if not o:
            continue
        cells = o.get("cells") or []
        rows.append(f"| {name} | {o.get('arch')} | {o.get('installed')} | "
                    + ", ".join(f"{c['heads']}x{c['tokens']}:{c['copies']}" for c in cells)
                    + " | " + ",".join(c["sha"][:6] for c in cells) + " |")
    return "\n".join(rows)


def _key(o: dict):
    return [(c["heads"], c["tokens"], c["copies"], c["sha"]) for c in o.get("cells") or []]


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    hp = problems(head)
    if hp:
        return True, "head: " + "; ".join(hp)
    if _key(base) != _key(head):
        return True, f"copies / outputs differ: base {_key(base)} head {_key(head)}"
    return False, "identical copies and byte-identical outputs in all 9 cells"


def state_is_fixed(name: str, o: dict):
    p = problems(o)
    return (not p, "; ".join(p))
