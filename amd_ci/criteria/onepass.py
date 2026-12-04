#!/usr/bin/env python3
"""Criteria for probes/onepass_probe.py: on Windows ROCm without Triton, head's one-pass int8 widen engages, is
bitwise the old widen and the formula for every int8 code and Klein weight shape, and is not slower."""
from __future__ import annotations
TITLE = "gfx1151 Windows: one-pass int8 weight widen (no Triton), bitwise and time vs the chunked widen"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]


def gates(obs: dict) -> list:
    h = obs.get("head") or {}
    rows = h.get("rows") or []
    return [("head ran", h.get("verdict") == "ok", str(h.get("error") or h.get("verdict"))[:200]),
            ("gate open on this host", bool(rows) and all(r.get("gate_open") for r in rows), str([r.get("gate_open") for r in rows])),
            ("all codes bitwise", all(v for v in (h.get("all_codes_bitwise") or {}).values()) and bool(h.get("all_codes_bitwise")), str(h.get("all_codes_bitwise"))),
            ("shapes bitwise vs old and formula", bool(rows) and all(r.get("new_eq_old") and r.get("new_eq_formula") for r in rows), str([(r.get("new_eq_old"), r.get("new_eq_formula")) for r in rows]))]


def head_is_worse(base: dict, head: dict) -> tuple:
    rows = head.get("rows") or []
    worse = [r for r in rows if r.get("ms_new") and r.get("ms_old") and r["ms_new"] > r["ms_old"] * 1.05]
    return bool(worse), f"{len(worse)} shapes slower"


def table(obs: dict) -> str:
    h = obs.get("head") or {}
    b = obs.get("base") or {}
    L = [f"head torch {h.get('torch')} hip {h.get('hip')} {h.get('platform')} {h.get('arch')}; base has_one_pass {b.get('has_one_pass')}",
         "", "| N x K | old chunked ms (head, gate shut) | one-pass ms | base chunked ms | bitwise old / formula |", "|---|---|---|---|---|"]
    bm = {(r["n"], r["k"]): r for r in b.get("rows") or []}
    for r in h.get("rows") or []:
        L.append(f"| {r['n']} x {r['k']} | {r.get('ms_old')} | {r.get('ms_new')} | {bm.get((r['n'], r['k']), {}).get('ms_old')} | "
                 f"{r.get('new_eq_old')} / {r.get('new_eq_formula')} |")
    return "\n".join(L)
