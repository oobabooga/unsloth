#!/usr/bin/env python3
"""Criteria for probes/q21chunk_probe.py (ledger I-c8c78e20): INT8-routed Qwen-Image-2.1 ROCm queries sent whole
instead of 512-row chunks. Measurement run, judged by hand against the bar below; the gates prove the arms ran on
gfx1151 with the right trees and that the new path engaged.

Bar (fixed before the run): >= 5% end-to-end s/image at 1536 or 2048 (median H vs median B), 1024 unchanged (inside
the B1/B2 spread), no OOM, peak memory not above base, LPIPS H vs B1 within the B2 vs B1 A/A noise plus the INT8 gate.
VOID: the base arms show no "short" INT8 outcomes at >= 1536 (no defect), or the head arms no extra "int8" calls.
"""
from __future__ import annotations

import statistics as st

TITLE = "gfx1151: Qwen-Image-2.1 ROCm query chunks vs the INT8 attention route (I-c8c78e20)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia"]


def _head(obs):
    return obs.get("head") or {}


def _timed(r):
    return [x for x in r.get("renders") or [] if x.get("kind", "timed") != "warm"]


def _nums(r):
    rows = _timed(r)
    route: dict = {}
    for x in rows:
        for k, v in (x.get("route_calls") or {}).items():
            route[k] = route.get(k, 0) + v
    walls = [x.get("wall_s") for x in rows if isinstance(x.get("wall_s"), (int, float))]
    return {"wall": st.median(walls) if walls else None, "n": len(walls),
            "alloc": max([x.get("alloc_gib") or 0 for x in rows] or [0]),
            "reserved": max([x.get("reserved_gib") or 0 for x in rows] or [0]), "route": route}


def gates(obs):
    h = _head(obs)
    out = [("head tree carries the fix", bool(h.get("has_full_query")), ""),
           ("base tree lacks the fix", h.get("base_has_full_query") is False, str(h.get("base_has_full_query"))),
           ("model fetched", (h.get("fetch") or {}).get("rc") == 0, str(h.get("fetch")))]
    for tag, r in (h.get("arms") or {}).items():
        out.append((f"{tag}: arm ok", r.get("verdict") == "ok" and r.get("rc") == 0,
                    f"rc={r.get('rc')} {str(r.get('error'))[:200]}"))
        out.append((f"{tag}: gfx1151", "gfx1151" in str(r.get("arch")), str(r.get("arch"))))
    return out


def table(obs):
    h = _head(obs)
    arms = h.get("arms") or {}
    lines = ["| arm | renders | median s/image | peak alloc GiB | peak reserved GiB | route calls |",
             "|---|---|---|---|---|---|"]
    for tag, r in arms.items():
        n = _nums(r)
        lines.append(f"| {tag} | {n['n']} | {n['wall']} | {n['alloc']} | {n['reserved']} | {n['route']} |")
    by_res: dict = {}
    for tag, r in arms.items():
        by_res.setdefault(r.get("res"), {}).setdefault(tag.split("_")[-1][0], []).append(_nums(r)["wall"])
    lines.append("")
    for res, d in sorted(by_res.items(), key = lambda x: x[0] or 0):
        b = [x for x in d.get("B", []) if x]
        hh = [x for x in d.get("H", []) if x]
        if b and hh:
            mb, mh = st.median(b), st.median(hh)
            lines.append(f"- {res}: B {b} H {hh}: H vs B {100 * (mh / mb - 1):+.2f}% (B spread "
                         f"{100 * (max(b) / min(b) - 1):.2f}%)")
    for fam, sc in (h.get("scores") or {}).items():
        for pr in (sc.get("vs_ref") or []) + (sc.get("pairs") or []):
            lines.append(f"- {pr['a']} vs {pr['b']}: n {pr['n']} lpips mean {pr['lpips_mean']} max {pr['lpips_max']}"
                         f" psnr {pr['psnr_mean']}")
        if sc.get("error"):
            lines.append(f"- {fam} scores error: {str(sc)[:400]}")
    return "\n".join(lines)


def head_is_worse(base, head):
    return False, "measurement run: see the table (judged by hand against the bar in the criteria docstring)"
