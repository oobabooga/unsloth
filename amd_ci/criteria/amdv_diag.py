"""Diagnostic: base (2026-12-18) against head on AMD, read from the per-run records."""
from __future__ import annotations

TITLE = "AMD: 2026-12-18 main against current main"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu"]


def _runs(o):
    return (o or {}).get("runs") or []


def gates(obs):
    n = len(_runs(obs.get("head")))
    return [("runs finished", n >= 2, str(n))]


def head_is_worse(base, head):
    bad = [r["tag"] for r in _runs(head) if r.get("rc") != 0]
    return False, f"{len(_runs(head))} runs, failed: {bad}"


def table(obs):
    rows = ["| run | rc | first step s | median step s | train s | total s | peak MB | last loss |", "|---|---|---|---|---|---|---|---|"]
    for r in _runs(obs.get("head")):
        p = r.get("phase_s") or {}
        rows.append(f"| {r['tag']} | {r.get('rc')} | {p.get('first_step')} | {r.get('median_step_s')} | {r.get('train_s')} | "
                    f"{r.get('total_s')} | {r.get('peak_alloc_mb')} | {(r.get('loss') or [None])[-1]} |")
    return "\n".join(rows)
