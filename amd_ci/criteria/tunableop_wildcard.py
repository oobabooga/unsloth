#!/usr/bin/env python3
"""Criteria for probes/tunableop_probe.py: base has no ROCm TunableOp wildcard reuse; head tunes once, serves other
lengths from wildcard rows, reuses the cached table, retunes after an interrupted run, and matches the default GEMM."""

from __future__ import annotations

TITLE = "ROCm TunableOp wildcard reuse across sequence lengths (torch 2.15, bf16)"
MODE = "differential"
NEEDS = ["gpu"]
REL_TOL = 2e-2


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran", "error" not in o, str(o.get("error", "ok"))[:200]))
        for tag, r in (o.get("runs") or {}).items():
            out.append((f"{name}: {tag} on ROCm torch 2.15", bool(r.get("hip")) and str(r.get("torch", "")).startswith("2.15")
                        and r.get("rc") == 0, f"torch {r.get('torch')} hip {r.get('hip')} rc {r.get('rc')} {r.get('tail', '')[-300:]}"))
    return out


def _checks(o):
    runs = o.get("runs") or {}
    ft, fc, it, ai = (runs.get(k) or {} for k in ("full_tune", "full_cached", "interrupted", "after_interrupt"))
    return [
        ("module present", bool(o.get("module"))),
        ("full_tune reaches wildcard phase with wildcard rows",
         (ft.get("state") or {}).get("phase") == "wildcard" and (ft.get("state") or {}).get("wildcard_rows", 0) > 0),
        ("full_tune logs wildcard hits at unseen lengths", ft.get("wildcard_hits_logged", 0) > 0),
        ("full_tune output matches default GEMM", ft.get("rel_diff_vs_default") is not None and ft["rel_diff_vs_default"] <= REL_TOL),
        ("table has wildcard rows, no partial file left", ft.get("wildcard_lines", 0) > 0 and not ft.get("partial_exists")),
        ("second run loads cached table", fc.get("phase_after_install") == "cached"),
        ("cached run logs wildcard hits", fc.get("wildcard_hits_logged", 0) > 0),
        ("cached run output matches default GEMM", fc.get("rel_diff_vs_default") is not None and fc["rel_diff_vs_default"] <= REL_TOL),
        ("interrupted run leaves no finished table", it.get("table_exists") is False),
        ("run after an interruption tunes again", ai.get("phase_after_install") == "tuning"
         and (ai.get("state") or {}).get("phase") == "wildcard"),
    ]


def table(obs):
    states = _states(obs)
    names = list(states)
    rows = ["| check | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    labels = [c for c, _ in _checks({})]
    per = {n: dict(_checks(o)) for n, o in states.items()}
    for c in labels:
        rows.append(f"| {c} | " + " | ".join("yes" if per[n][c] else "no" for n in names) + " |")
    for n, o in states.items():
        for tag, r in (o.get("runs") or {}).items():
            rows.append(f"| {n} {tag} | state {r.get('state')} hits {r.get('wildcard_hits_logged')} rel {r.get('rel_diff_vs_default')} |" + " |" * (len(names) - 1))
    return "\n".join(rows)


def base_shows_defect(base):
    ok = dict(_checks(base))
    missing = not ok["full_tune logs wildcard hits at unseen lengths"]
    return missing, "base has no wildcard reuse" if missing else "base already reuses tunings via wildcards"


def head_is_fixed(head):
    bad = [c for c, v in _checks(head) if not v]
    return not bad, "all checks pass" if not bad else "failed: " + ", ".join(bad)
