#!/usr/bin/env python3
"""Criteria for probes/cpread_probe.py: FLUX.3 Klein / Krea-2 cold load through the per-component assembler, main (M)
vs head (H) vs head with UNSLOTH_CUSTOM_PIPELINE_PREAD=0 (O), plus forced pread (MP / HP).

Regression mode, head_is_worse when: a head-side pytest case fails; any arm errors; the rendered pixels differ between
any two arms of one model; the head arm's median load is slower than main's by more than max(10%, the M / O spread)
while the gate kept mmap (then nothing should have changed). Gates: both pytest runs collected, every arm recorded."""

from __future__ import annotations

import statistics

TITLE = "gfx1151: FLUX.3 Klein / Krea-2 cold load, per-component assemblers inside the pread scope (exclusive GPU)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "discrete_gpu"]


def _res(head: dict) -> dict:
    return head.get("results") or {}


def _arms(head: dict) -> dict:
    return {k: v for k, v in (_res(head).get("arms") or {}).items() if not k.startswith("W")}


def gates(obs: dict) -> list:
    head, base = obs.get("head") or {}, obs.get("base") or {}
    arms = _arms(head)
    bad = sorted(k for k, v in arms.items() if v.get("verdict") != "ok")
    return [("base pytest collected", bool((base.get("pytest") or {}).get("cases")),
             str((base.get("pytest") or {}).get("rc"))),
            ("head pytest collected", bool((head.get("pytest") or {}).get("cases")),
             str((head.get("pytest") or {}).get("rc"))),
            ("arms recorded", bool(arms), f"{len(arms)} arms, driver rc {head.get('driver_rc')}, errors {bad}")]


def head_is_worse(base: dict, head: dict) -> tuple:
    failed = sorted(k for k, v in ((head.get("pytest") or {}).get("cases") or {}).items() if v == "failed")
    if failed:
        return True, f"head tests failed: {failed[:5]}"
    arms = _arms(head)
    bad = sorted(k for k, v in arms.items() if v.get("verdict") != "ok")
    if bad:
        return True, f"arms failed: {bad}"
    summary = _res(head).get("summary") or {}
    notes = []
    for model, s in summary.items():
        if s.get("distinct_image_sha", 0) > 1:
            return True, f"{model}: renders differ across arms"
        rows = s.get("arms") or {}
        m, h, o = (rows.get(k) or {} for k in ("M", "H", "O"))
        if m.get("load_s") and h.get("load_s"):
            engaged = any(h.get("engaged") or [])
            spread = max([max(r["load_s"]) - min(r["load_s"]) for r in (m, o) if len(r.get("load_s") or []) > 1]
                         or [0.0])
            bar = max(0.10 * m["load_median"], spread)
            if not engaged and h["load_median"] > m["load_median"] + bar:
                return True, f"{model}: head load {h['load_median']} s vs main {m['load_median']} s (bar {bar:.2f})"
            notes.append(f"{model}: H {h['load_median']} vs M {m['load_median']} s, engaged {engaged}")
    return False, "; ".join(notes) or "no timing"


def table(obs: dict) -> str:
    head = obs.get("head") or {}
    res = _res(head)
    L = [f"platform {res.get('platform')}, copy {res.get('copy')}, driver rc {head.get('driver_rc')}, "
         f"{head.get('driver_seconds')} s", "",
         "| model | arm | load s | components s | reader reads | gate | peak RSS GiB | min avail GiB | render s | sha |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in sorted((res.get("arms") or {}).items()):
        dec = (r.get("reader_decision") or {}).get("reader")
        comp = round(sum(c.get("seconds", 0) for c in r.get("components") or []), 2)
        L.append(f"| {r.get('model')} | {k} | {r.get('load_s')} | {comp} | {r.get('reads')} | {dec} | "
                 f"{r.get('peak_rss_gib')} | {r.get('min_avail_gib')} | {r.get('render_s')} | "
                 f"{str(r.get('image_sha256'))[:12]} |")
    L += ["", "Summary: " + str(res.get("summary"))]
    if res.get("fetch"):
        L += ["", "Fetch: " + str({m: (f.get('rc'), f.get('gib'), f.get('seconds')) for m, f in res['fetch'].items()})]
    if res.get("skipped"):
        L += ["", f"Skipped: {res['skipped']}"]
    return "\n".join(L)
