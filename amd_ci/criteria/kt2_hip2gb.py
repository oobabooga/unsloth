#!/usr/bin/env python3
"""Criteria: per-weight AdamW on gfx1151, a 2 GiB+ weight stepped after a small one must update every element.
Fix mode: the base shows the defect (elements past the 32-bit buffer range untouched or wrong), the head does not."""
from __future__ import annotations
TITLE = "unsloth #23102 follow up: HIP launcher cache, 2 GiB+ tensor after a small one, base vs head"
MODE = "fix"
NEEDS = ["rocm", "gpu"]
CELLS = ("adamw32_env", "adamw8_env", "adamw32_groups")

def _c(o, k):
    return ((o or {}).get("cells") or {}).get(k) or {}

def _good(c):
    return c.get("ok") is True and c.get("n_differ_from_first") == 0 and c.get("n_unchanged") == 0 and all(
        v == 0 for k, v in c.items() if k.startswith("state_") and k.endswith("_n_differ_from_first"))

def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for k in CELLS:
            c = _c(o, k)
            f = str(c.get("ab_file") or "").replace("\\", "/"); ck = str(o.get("checkout") or "").replace("\\", "/")
            out.append((f"{name} {k} ran on gfx1151 from its own checkout", c.get("ok") is True and "gfx1151" in str(c.get("arch"))
                        and bool(ck) and f.startswith(ck) and c.get("small_changed") is True,
                        f"{c.get('error') or ''} arch={c.get('arch')} file={f}"[:400]))
    return out

def head_is_fixed(base, head):
    bad_base = [k for k in CELLS if _c(base, k).get("ok") and not _good(_c(base, k))]
    bad_head = [k for k in CELLS if not _good(_c(head, k))]
    if not bad_base:
        return False, "base shows no defect in any cell (VOID as a fix proof)"
    if bad_head:
        return False, f"head still wrong in {bad_head}"
    return True, f"base wrong in {bad_base}; head updates every element in every cell"

def table(obs):
    rows = ["| state | cell | torch / triton | storage bytes | first / last | unchanged | differ | states differ | launchers small->big |", "|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name) or {}
        for k in CELLS:
            c = _c(o, k)
            if not c.get("ok"):
                rows.append(f"| {name} | {k} | error | {str(c.get('error'))[:150]} | | | | | |"); continue
            sd = {kk: v for kk, v in c.items() if kk.startswith("state_") and kk.endswith("_n_differ_from_first")}
            rows.append(f"| {name} | {k} | {c.get('torch')} / {c.get('triton')} | {c.get('big_storage_bytes')} | {c.get('first')} / {c.get('last')} | "
                        f"{c.get('n_unchanged')} | {c.get('n_differ_from_first')} | {sd} | {c.get('launchers_after_small')}->{c.get('launchers_after_big')} |")
    return "\n".join(rows)
