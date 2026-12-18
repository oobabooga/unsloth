#!/usr/bin/env python3
"""Criteria for #24442: on Windows gfx1151 the base's fast_upload leaves the integrated GPU on the stock copy;
the head stages it through the ring, byte-identical, faster than the stock copy measured in the same process."""
from __future__ import annotations

TITLE = "Windows ROCm iGPU fast_upload ring, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows"]


def _env(o: dict) -> list[str]:
    if not o or o.get("_missing_output") or o.get("_parse_error"):
        return ["probe wrote no usable JSON"]
    out = []
    if o.get("error"):
        out.append(f"probe error: {o['error']}")
    if not o.get("hip"):
        out.append("not a ROCm torch")
    if "gfx1151" not in str(o.get("arch") or ""):
        out.append(f"arch {o.get('arch')!r}")
    if o.get("platform") != "win32":
        out.append(f"platform {o.get('platform')}")
    if o.get("integrated") is not True:
        out.append(f"device not classified integrated ({o.get('integrated')})")
    if o.get("identical") is not True:
        out.append("device copies not byte-identical")
    return out


def gates(obs: dict):
    return [(f"{n}: Windows ROCm gfx1151 iGPU, copies byte-identical", not _env(obs.get(n) or {}),
             "; ".join(_env(obs.get(n) or {})) or "ok") for n in ("base", "head")]


def base_shows_defect(base: dict) -> bool:
    return not _env(base) and all(not e for e in base.get("engaged") or [1])


def head_is_fixed(head: dict) -> bool:
    e = head.get("engaged") or []
    return (not _env(head) and bool(e) and all(x and x > 0 for x in e)
            and head.get("fast_median", 1e9) < 0.9 * head.get("stock_median", 0))


def state_is_fixed(name: str, o: dict):
    ok = head_is_fixed(o)
    return ok, "" if ok else f"engaged {o.get('engaged')} fast {o.get('fast_median')} stock {o.get('stock_median')}"


def table(obs: dict) -> str:
    rows = ["| state | integrated | engaged | stock s (median) | fast_upload s (median) | identical | db seeded | warm-up started | log |",
            "|---|---|---|---|---|---|---|---|---|"]
    for n in ("base", "head", "merge"):
        o = obs.get(n)
        if not o:
            continue
        warm = [l for l in o.get("log") or [] if "warm" in l or "fast_upload" in l]
        rows.append(f"| {n} | {o.get('integrated')} | {o.get('engaged')} | {o.get('stock_s')} ({o.get('stock_median')}) | "
                    f"{o.get('fast_s')} ({o.get('fast_median')}) | {o.get('identical')} | {o.get('db_seeded')} | "
                    f"{o.get('warm_started', '-')} | {' / '.join(warm)[:400]} |")
    return "\n".join(rows)
