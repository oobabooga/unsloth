#!/usr/bin/env python3
"""Criteria for probes/h3rm_probe.py: MiniMax-H3-Image Auto, base vs head (H3 row-mod kernels on ROCm), A/A per
state. Diagnostic: the table carries steady s/step, end to end s/image, the row-mod engagement and the kernel check;
the speed and pixel verdicts are made offline from the downloaded arms (s/step deltas vs the A/A band, PNG hashes)."""

from __future__ import annotations

import re

TITLE = "gfx1151: MiniMax-H3-Image Auto, H3 row-mod kernels on ROCm, base vs head (diagnostic)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "windows", "multi_gpu"]


def _arms(o: dict) -> list:
    return [a for a in (o or {}).get("arms") or [] if a.get("verdict") == "ok" and a.get("arm") != "kcheck"]


def _kc(o: dict) -> dict:
    return next((a for a in (o or {}).get("arms") or [] if a.get("arm") == "kcheck"), {})


def gates(obs: dict) -> list:
    base, head = obs.get("base") or {}, obs.get("head") or {}
    nb, nh = len(_arms(base)), len(_arms(head))
    want = len([x for x in str(base.get("requested_arms") or "").split(",") if x])
    hk = _kc(head)
    fused = [((a.get("rowmod") or {}).get("stats") or {}).get("fused", 0) for a in _arms(head)]
    return [("every arm ran (both states)", want > 0 and nb == want and nh == want, f"base {nb} head {nh} want {want}"),
            ("head kernel check bit-exact", bool(hk.get("all_equal")), str(hk.get("rows"))[:300] + str(hk.get("error"))[:300]),
            ("head engaged the row-mod kernels", bool(fused) and all(f > 0 for f in fused), str(fused))]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (judged offline)"


def _steady(a: dict) -> list:
    return [g.get("steady_ms_from2") for g in a.get("gens") or []]


def table(obs: dict) -> str:
    L = ["| state | arm | load s | s/img gen1..4 | steady ms/step gen1..4 | rowmod stats | blocks |",
         "|---|---|---|---|---|---|---|"]
    for s in ("base", "head"):
        for a in _arms(obs.get(s) or {}):
            rm = a.get("rowmod") or {}
            L.append(f"| {s} | {a.get('i')}:{a['arm']} | {a.get('load_s')} | "
                     f"{[g.get('s_per_image') for g in a.get('gens') or []]} | {_steady(a)} | {rm.get('stats')} | "
                     f"{rm.get('installed_blocks')} |")
    for s in ("base", "head"):
        k = _kc(obs.get(s) or {})
        L.append(f"\nkcheck {s}: eligible {k.get('eligible_bf16')} all_equal {k.get('all_equal')} "
                 f"opts {k.get('launch_opts')} err {str(k.get('error'))[:200]}")
    return "\n".join(L)
