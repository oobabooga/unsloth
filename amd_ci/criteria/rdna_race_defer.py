#!/usr/bin/env python3
"""Criteria for probes/rdna_race_defer_probe.py: the RDNA int8 tile race deferred to idle time on gfx1151 Linux.

Gates prove the harness measured what it claims: every process ok, the native RDNA path ran, each arm imported its
own tree (base without the defer, head with it), the base and inline arms raced on the request thread (the defect),
off never raced. Diagnostic: the acceptance numbers are read from the table, not judged here."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: RDNA int8 tile race deferred to idle time, Qwen-Image-2.1 (timing, exclusive GPU)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]


def _runs(head: dict, prefix: str) -> list:
    return [r for k, r in sorted((head.get("runs") or {}).items()) if k.startswith(prefix)]


def gates(obs: dict) -> list:
    head = obs.get("head") or {}
    runs = head.get("runs") or {}
    bad = [k for k, r in runs.items() if not r.get("ok")]
    rep = lambda r: r.get("report") or {}  # noqa: E731
    base = _runs(head, "a_base")
    heads = [r for k, r in runs.items() if k.startswith(("a_off", "a_defer", "a_inline", "b_", "a2_"))]
    defer_a = _runs(head, "a_defer") + _runs(head, "a2_defer")
    inline_a = _runs(head, "a_inline") + _runs(head, "a2_inline") + base
    off = _runs(head, "a_off") + _runs(head, "b_off") + _runs(head, "a2_off")
    return [
        ("probe finished", head.get("verdict") == "ok", str(head.get("verdict"))[:200]),
        ("every process ok", not bad and len(runs) >= 9, ",".join(bad) or str(len(runs))),
        ("native RDNA int8 path ran", all(rep(r).get("today_calls", 0) + rep(r).get("tile_calls", 0) > 0
                                          for r in runs.values()), ""),
        ("arms import their own tree", all(not r.get("has_defer") for r in base) and all(r.get("has_defer")
                                                                                       for r in heads), ""),
        ("base / inline race on the request thread (defect shown)",
         bool(inline_a) and all(r["renders"][0].get("decides_request", 0) > 0 for r in inline_a), ""),
        ("defer arms raced in units", bool(defer_a) and all(r.get("units") for r in defer_a), ""),
        ("off arms never race", all(rep(r).get("races", 0) == 0 and not r.get("decides") and not r.get("units")
                                    for r in off), ""),
    ]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (every arm runs in the head state's probe)"


def _med(v: list) -> str:
    v = [x for x in v if isinstance(x, (int, float))]
    if not v:
        return "-"
    return f"{statistics.median(v):.2f} [{min(v):.2f}-{max(v):.2f}]"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    L = ["| arm | n | render1 s | req decides r1 | idle s | render2 s | 1344 s | units | published | hash r1 | hash r2 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in ("a_base", "a_off", "a_defer", "a_inline", "b_off", "b_defer", "b_inline", "a2_off", "a2_defer",
              "a2_inline"):
        rs = _runs(head, p)

        def col(i, f):
            return [r["renders"][i][f] for r in rs if len(r.get("renders") or []) > i]

        def hashes(i):
            return sorted({",".join(h) for h in col(i, "hash")})
        L.append(f"| {p} | {len(rs)} | {_med(col(0, 'wall_s'))} | {col(0, 'decides_request')} | "
                 f"{_med([(r.get('idles') or [{}])[0].get('done_s') for r in rs])} | {_med(col(1, 'wall_s'))} | "
                 f"{_med(col(2, 'wall_s'))} | {[len(r.get('units') or []) for r in rs]} | "
                 f"{[(r.get('report') or {}).get('published') for r in rs]} | {hashes(0)} | {hashes(1)} |")
    return "\n".join(L)
