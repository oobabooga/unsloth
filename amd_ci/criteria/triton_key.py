#!/usr/bin/env python3
"""Differential: at base the load builds Triton's key itself; at head the page's thread did, once, and the check agrees."""
from __future__ import annotations

TITLE = "Who builds Triton's key before the first INT8 attention check"
MODE = "differential"
NEEDS = ["gpu", "rocm"]


def _runs(o: dict, arm: str) -> list:
    return (o.get("arms") or {}).get(arm) or []


def gates(obs: dict) -> list:
    out = []
    for name, o in obs.items():
        if name.startswith("_"):
            continue
        rows = [r for a in (o.get("arms") or {}) for r in _runs(o, a)]
        bad = [r.get("error") for r in rows if r.get("error") or r.get("rc")]
        out.append((f"{name}: every run ended", bool(rows) and not bad, str(bad)[:300]))
        out.append((f"{name}: ROCm torch sees the card", all(r.get("hip") and r.get("cuda") for r in rows), str(rows[0].get("arch")) if rows else "-"))
        out.append((f"{name}: Triton present and chosen", all(r.get("triton") and r.get("impl") == "triton" for r in rows), str({(r.get("triton"), r.get("impl")) for r in rows})))
        out.append((f"{name}: INT8 attention check ok", all((r.get("verdict") or {}).get("ok") for r in rows), str([r.get("verdict") for r in rows][:1])))
    return out


def table(obs: dict) -> str:
    lines = ["| state | arm | built before the load by | all builds (thread, s) | check s |", "|---|---|---|---|---|"]
    for name, o in obs.items():
        if name.startswith("_"):
            continue
        for arm in o.get("arms") or {}:
            for r in _runs(o, arm):
                lines.append(f"| {name} | {arm} | {r.get('built_before_load')} | {r.get('built_by')} | {r.get('verdict_s')} |")
    return "\n".join(lines)


def base_shows_defect(o: dict):
    rows = _runs(o, "key_page_5s")
    bad = bool(rows) and all(not r.get("built_before_load") and r.get("built_by") for r in rows)
    return bad, "the load builds the key itself" if bad else "the key was ready before the load"


def head_is_fixed(o: dict):
    rows = _runs(o, "key_page_5s") + _runs(o, "key_load_at_once")
    ok = bool(rows) and all([n for n, _ in r.get("built_by", [])] == ["unsloth-triton-key"] and r.get("started") is True and r.get("again") is False for r in rows)
    return ok, "one build, on the page's thread, in every run" if ok else str([r.get("built_by") for r in rows])
