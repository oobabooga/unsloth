#!/usr/bin/env python3
"""Criteria for probes/rotq_e2e_probe.py run as the rotq dynamic-shape fix check (FLUX.3 klein int8 W8A8, gfx1151):
base = origin/main, head = the fix. Arms named edit* render an edit (one reference image), t2i* text to image.
Defect: an int8 edit fails on base (Inductor NameError in the compiled rotq call). Fixed: every head edit generation
renders, every head t2i image is pixel identical to base's for the same seed, and the RDNA rotq kernel ran."""

from __future__ import annotations

TITLE = "gfx1151: FLUX.3 klein int8 W8A8 edit, compiled rotq op under dynamic shapes (base main vs fix)"
MODE = "differential"
NEEDS = ["gpu", "rocm", "nvidia", "multi_gpu"]


def _arms(st: dict, prefix: str) -> list:
    return [a for a in (st or {}).get("arms") or [] if str(a.get("arm", "")).startswith(prefix)]


def _errors(arm: dict) -> list:
    out = [g["error"] for g in arm.get("gens") or [] if g.get("error")]
    if arm.get("verdict") != "ok":
        out.append(str(arm.get("error") or arm.get("verdict")))
    return out


def _rendered(arm: dict) -> int:
    return sum(1 for g in arm.get("gens") or [] if g.get("pix_sha"))


def _pix(st: dict, prefix: str) -> dict:
    out: dict = {}
    for a in _arms(st, prefix):
        for g in a.get("gens") or []:
            if g.get("pix_sha"):
                out.setdefault(g["gen"], set()).add(g["pix_sha"])
    return out


def gates(obs: dict) -> list:
    base, head = obs.get("base") or {}, obs.get("head") or {}
    ran = [a for a in _arms(base, "") + _arms(head, "") if (a.get("launch_counts") or {}).get("_launch_rotq", 0) > 0]
    return [("every arm loaded int8 W8A8 on gfx1151 and ran the RDNA rotq kernel",
             len(ran) == len(_arms(base, "")) + len(_arms(head, "")) and bool(ran),
             str([(a.get("arm"), a.get("launch_counts"), str(a.get("error"))[:120]) for a in
                  _arms(base, "") + _arms(head, "")])[:700]),
            ("base and head both ran edit and t2i arms",
             all(_arms(st, p) for st in (base, head) for p in ("edit", "t2i")), ""),
            ("t2i pixels identical to base, every generation", _t2i_same(base, head),
             f"base {_pix(base, 't2i')} head {_pix(head, 't2i')}"[:500])]


def _t2i_same(base: dict, head: dict) -> bool:
    bp, hp = _pix(base, "t2i"), _pix(head, "t2i")
    return bool(bp) and bp.keys() == hp.keys() and all(bp[g] == hp[g] and len(bp[g]) == 1 for g in bp)


def base_shows_defect(base: dict) -> tuple:
    edits = _arms(base, "edit")
    errs = [e for a in edits for e in _errors(a)]
    hit = [e for e in errs if "NameError" in e or "is not defined" in e]
    return bool(hit), f"base edit errors: {errs[:2]}" if errs else "base edit arms rendered every generation"


def head_is_fixed(head: dict) -> tuple:
    return state_is_fixed("head", head)


def state_is_fixed(name: str, st: dict, base: dict = None) -> tuple:
    edits = _arms(st, "edit")
    errs = [e for a in edits for e in _errors(a)]
    n = sum(_rendered(a) for a in edits)
    want = sum(len(a.get("gens") or []) for a in edits)
    ok = bool(edits) and not errs and n == want and n > 0
    return ok, f"{name}: {n}/{want} edit generations rendered, errors {errs[:2]}"


def table(obs: dict) -> str:
    base, head = obs.get("base") or {}, obs.get("head") or {}
    L = ["| state | arm | verdict | rendered | s/image | steady ms/step | errors |", "|---|---|---|---|---|---|---|"]
    for name, st in (("base", base), ("head", head)):
        for a in _arms(st, ""):
            gs = a.get("gens") or []
            L.append(f"| {name} | {a.get('arm')} | {a.get('verdict')} | {_rendered(a)}/{len(gs)} | "
                     f"{[g.get('s_per_image') for g in gs]} | {[g.get('steady_ms_from2') for g in gs]} | "
                     f"{[str(e)[:160] for e in _errors(a)][:2]} |")
    L += ["", f"t2i pixels head == base (every generation, one hash each): {_t2i_same(base, head)}"]
    return "\n".join(L)
