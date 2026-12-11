#!/usr/bin/env python3
"""Criteria for probes/wan_fused_probe.py (PR 22832): on gfx1151 the base keeps the stock Wan block (fused never
engages), the head engages the fused block, matches stock bit for bit, is not slower than stock in the same process,
and a late UNSLOTH_DIFFUSION_WAN_FUSED_ROCM=0 restores the exact stock output."""

from __future__ import annotations

TITLE = "Wan fused block on gfx1151: engagement, bit identity, speed, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
EXPECT_ARCH = "gfx1151"


def _env(o: dict) -> list[str]:
    if not o:
        return ["no observation"]
    if o.get("_missing_output") or o.get("_parse_error"):
        return [f"probe wrote no usable JSON (rc {o.get('_probe_rc')})"]
    if o.get("_probe_rc") not in (None, 0):
        return [f"probe exited {o['_probe_rc']}"]
    if o.get("error"):
        return [f"probe raised {o['error']}"]
    out = []
    if not o.get("hip"):
        out.append(f"torch {o.get('torch')} is not ROCm")
    if EXPECT_ARCH not in str(o.get("arch") or ""):
        out.append(f"arch {o.get('arch')!r} is not {EXPECT_ARCH}")
    if not o.get("finite"):
        out.append("stock / installed output not finite")
    return out


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        e = _env(o)
        out.append((f"{name}: probe ran on ROCm {EXPECT_ARCH}", not e,
                    "; ".join(e) or f"torch {o.get('torch')} triton {o.get('triton')} diffusers {o.get('diffusers')}"))
    return out


def base_shows_defect(base: dict) -> bool:
    c = base.get("counts") or {}
    return not base.get("installed") and int(c.get("fused", 0) or 0) == 0


def _head_problems(h: dict) -> list[str]:
    c = h.get("counts") or {}
    p = []
    if not h.get("installed"):
        p.append(f"not installed (wanted={h.get('wanted')})")
    if int(c.get("fused", 0) or 0) <= 0:
        p.append(f"fused never engaged (counts {c})")
    if int(c.get("stock", 0) or 0) != 0:
        p.append(f"stock fallbacks {c.get('stock')}")
    if not h.get("bit_equal"):
        p.append(f"fused != stock (max abs {h.get('max_abs_diff')})")
    if not h.get("kill_switch_bit_equal") or h.get("kill_switch_fused_delta") != 0:
        p.append("late kill switch did not restore exact stock")
    s, f = h.get("stock_median_ms"), h.get("installed_median_ms")
    if not (isinstance(s, (int, float)) and isinstance(f, (int, float)) and f <= s * 1.02):
        p.append(f"fused median {f} ms vs stock {s} ms (slower beyond 2%)")
    return p


def head_is_fixed(head: dict) -> bool:
    return not _head_problems(head)


def state_is_fixed(name: str, o: dict):
    p = _head_problems(o)
    return (not p, "; ".join(p))


def table(obs: dict) -> str:
    rows = ["| state | installed | fused / stock calls | bit equal | stock median ms | installed median ms | ratio | problems |",
            "|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head"):
        o = obs.get(name)
        if not o:
            continue
        c = o.get("counts") or {}
        s, f = o.get("stock_median_ms"), o.get("installed_median_ms")
        r = f"{f / s:.3f}" if isinstance(s, (int, float)) and isinstance(f, (int, float)) and s else "-"
        prob = "; ".join(_env(o) + (_head_problems(o) if name == "head" else [])) or "none"
        rows.append(f"| {name} | {o.get('installed')} | {c.get('fused', '-')} / {c.get('stock', '-')} | "
                    f"{o.get('bit_equal')} | {s if s is None else f'{s:.1f}'} | {f if f is None else f'{f:.1f}'} | {r} | {prob} |")
    return "\n".join(rows)
