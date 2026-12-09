#!/usr/bin/env python3
"""Criteria for probes/rotq_bench_probe.py: microbench of the RDNA rotq kernel vs candidate rewrites on gfx1151 (base
tree only). Gates prove the probe ran on the card and that candidates were compared bit for bit; the table carries
per-shape ms and identity."""

from __future__ import annotations

TITLE = "gfx1151: RDNA rotq_rows microbench, shipped vs candidates (timing, exclusive GPU)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["gpu", "rocm", "exclusive_gpu", "nvidia", "multi_gpu"]


def _base(obs: dict) -> dict:
    return obs.get("base") or {}


def gates(obs: dict) -> list:
    b = _base(obs)
    p1 = b.get("p1") or []
    n_ident = sum(1 for r in p1 for c in r.get("cands", {}).values() if c.get("bit_identical"))
    return [("probe ran", b.get("verdict") == "ok", str(b.get("errors"))[:400]),
            ("on gfx1151 / 8060S", "8060" in str(b.get("device")) or "gfx1151" in str(b.get("device")),
             str(b.get("device"))),
            ("candidates compared", n_ident > 0, f"{n_ident} bit-identical (config, shape) cells")]


def head_is_worse(base: dict, head: dict) -> tuple:
    return False, "measurement only (base tree)"


def table(obs: dict) -> str:
    b = _base(obs)
    L = [f"torch {b.get('torch')} triton {b.get('triton')} {b.get('device')} studio tile {b.get('studio_rotq_tile')} "
         f"warps {b.get('studio_rotq_warps')}", "", "A/A: " + str(b.get("aa")), "", f"p2 pick: {b.get('p2_pick')}", "",
         "| phase | K | M | studio ms (before/after) | best identical | ms | non-identical | errors |",
         "|---|---|---|---|---|---|---|---|"]
    for ph in ("p1", "p2"):
        for r in b.get(ph) or []:
            c = r.get("cands", {})
            ident = sorted((v["ms"], k) for k, v in c.items() if v.get("bit_identical") and "ms" in v)
            bad = [k for k, v in c.items() if v.get("bit_identical") is False]
            err = [k for k, v in c.items() if "error" in v]
            best = ident[0] if ident else (None, None)
            L.append(f"| {ph} | {r['k']} | {r['m']} {r.get('dtype')} | {r.get('studio_ms_before')} / "
                     f"{r.get('studio_ms_after')} | {best[1]} | {best[0]} | {len(bad)} | {len(err)} |")
    return "\n".join(L)
