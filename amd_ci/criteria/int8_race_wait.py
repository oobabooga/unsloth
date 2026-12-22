#!/usr/bin/env python3
"""Criteria for probes/int8_race_wait_probe.py: the int8 tile search between two back-to-back renders on gfx1151.

Defect: a render waits for a whole search unit (hundreds of ms and more). Fixed: no wait above LIMIT_MS, the waits of a
session add up to no more than the base's, the search still finishes, and every render's output stays the same.
"""
from __future__ import annotations
from statistics import median

TITLE = "gfx1151: how long a render waits for the int8 tile search"
MODE = "differential"
NEEDS = ["gpu", "rocm", "exclusive_gpu"]
LIMIT_MS = 250  # the target is about 200 ms


def _runs(o): return [r for r in (o or {}).get("runs") or [] if not r.get("error")]
def _med(o, k): return median(r[k] for r in _runs(o)) if _runs(o) else float("nan")


def gates(obs):
    g = []
    for n in ("base", "head"):
        o = obs.get(n) or {}; rs = _runs(o); allr = o.get("runs") or []
        g += [(f"{n}: every repeat ran", len(rs) >= 3 and len(rs) == len(allr), str([r.get("error") for r in allr if r.get("error")])[-300:].replace("|", "/").replace("\\n", " ")),
              (f"{n}: imported its own tree", bool(rs) and all(r["imported"].startswith(o["checkout"]) for r in rs), str([r["imported"] for r in rs][:1])),
              (f"{n}: the search is on for this card", bool(rs) and all(r["arch_ok"] and r["enabled"] for r in rs), str([r["prepare"] for r in rs][:1])),
              (f"{n}: the search ran", bool(rs) and all(r["races"] for r in rs), str([r["races"] for r in rs]))]
    b, h = (sum(sum(r["work_ms"][-3:]) for r in _runs(obs.get(n))) for n in ("base", "head"))
    g.append(("card free: warm renders of both trees within 30%", bool(b and h) and max(b, h) / min(b, h) < 1.3, f"base {b:.0f} ms head {h:.0f} ms"))
    return g


def table(obs):
    L = ["| tree | repeat | renders | longest wait ms | sum of waits ms | slices | races | pending | output same | errors |", "|---|---|---|---|---|---|---|---|---|---|"]
    for n in ("base", "head"):
        for i, r in enumerate((obs.get(n) or {}).get("runs") or []):
            L.append(f"| {n} | {i} | " + (f"{r['renders']} | {r['max_ms']} | {r['sum_ms']} | {r['slices']} | {r['races']} | {r['pending']} | {r['same']} | {r['errors']} |" if not r.get("error") else "failed | | | | | | | |"))
    return "\n".join(L + ["", *(f"{n} waits {i}: {r.get('waits_ms')}; picks {r.get('picks')}" for n in ("base", "head") for i, r in enumerate((obs.get(n) or {}).get("runs") or []))])


_BASE = {}


def base_shows_defect(base):
    _BASE["sum"] = _med(base, "sum_ms"); m = _med(base, "max_ms"); return m > LIMIT_MS, f"longest wait, median of repeats, {m:.0f} ms"


def head_is_fixed(head):
    rs = _runs(head); bad = []
    if max((r["max_ms"] for r in rs), default = 1e9) > LIMIT_MS: bad.append(f"a render waited {max(r['max_ms'] for r in rs):.0f} ms")
    if not all(r["same"] for r in rs): bad.append("output changed between renders")
    if any(r["pending"] or r["errors"] for r in rs): bad.append("the search did not finish cleanly")
    if not _med(head, "sum_ms") <= _BASE.get("sum", float("nan")): bad.append(f"the waits add up to {_med(head, 'sum_ms'):.0f} ms, base {_BASE.get('sum')} ms")
    return not bad, "; ".join(bad) or f"longest wait {max(r['max_ms'] for r in rs):.0f} ms, median sum {_med(head, 'sum_ms'):.0f} ms"
