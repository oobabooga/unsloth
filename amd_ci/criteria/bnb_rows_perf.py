#!/usr/bin/env python3
"""Criteria for probes/bnb_rows_perf_probe.py (gfx1151, bitsandbytes fused 4-bit GEMM for 2..512 decode rows).

Each state times its own selected path beside dequantize + GEMM and bitsandbytes' fused matmul in the same
process, so each state is judged on its own numbers.

Defect (base): some cell of 17..512 rows where bitsandbytes fuses every projection and its fused matmul beats
dequantize + GEMM by more than WIN, yet fast_linear_forward dequantizes (0 fused calls).
Fixed (head): every cell of 17..512 rows where bitsandbytes fuses every projection runs fused (n_proj calls);
cells where it declines every projection run no fused call; no cell's selected path is slower than the faster
of the two alternatives by more than SLOW plus its measured spread; above 512 rows nothing fused; selected
error no worse than ERR_MULT x the worse of the two alternatives.
"""

from __future__ import annotations

TITLE = "gfx1151 bitsandbytes fused 4-bit GEMM rows rule (2..512), base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu", "exclusive_gpu"]

EXPECT_ARCH = "gfx1151"
WIN = 0.10
SLOW = 0.10
ERR_MULT = 1.5
MAX_ROWS = 512


def env_problems(o: dict) -> list[str]:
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
        out.append("torch is not a ROCm build")
    if EXPECT_ARCH not in str(o.get("arch") or ""):
        out.append(f"arch {o.get('arch')!r} is not {EXPECT_ARCH}")
    if not o.get("cells"):
        out.append("no cells measured")
    return out


def _all(picks, v):
    return bool(picks) and all(p is v for p in picks)


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        p = env_problems(obs.get(name) or {})
        o = obs.get(name) or {}
        out.append((f"{name}: ROCm torch on {EXPECT_ARCH}, every cell measured", not p,
                    "; ".join(p) or f"torch {o.get('torch')} bnb {o.get('bnb')} {o.get('arch')}"))
    b, h = obs.get("base") or {}, obs.get("head") or {}
    out.append(("same bitsandbytes in both states", b.get("bnb") == h.get("bnb"), f"{b.get('bnb')} / {h.get('bnb')}"))
    return out


def base_defects(o: dict) -> list[str]:
    out = []
    for c in o.get("cells") or []:
        ms = c["ms"]
        if (17 <= c["rows"] <= MAX_ROWS and _all(c["bnb_picks"], True) and c["fused_calls"] == 0
                and ms["fused"] < ms["dequant"] * (1 - WIN)):
            out.append(f"{c['model']} {c['dtype']} {c['rows']} rows: dequantized {ms['selected']:.3f} ms, "
                       f"fused would be {ms['fused']:.3f} ms")
    return out


def head_problems(o: dict) -> list[str]:
    out = []
    for c in o.get("cells") or []:
        tag = f"{c['model']} {c['dtype']} {c['rows']} rows"
        ms, sp, err = c["ms"], c["spread"], c["err"]
        rows, n = c["rows"], c["n_proj"]
        if rows > MAX_ROWS and c["fused_calls"]:
            out.append(f"{tag}: {c['fused_calls']} fused calls above {MAX_ROWS} rows")
        if 17 <= rows <= MAX_ROWS and _all(c["bnb_picks"], True) and c["fused_calls"] != n:
            out.append(f"{tag}: bitsandbytes fuses, but {c['fused_calls']}/{n} projections ran fused")
        if _all(c["bnb_picks"], False) and c["fused_calls"]:
            out.append(f"{tag}: bitsandbytes dequantizes, yet {c['fused_calls']} fused calls")
        best = min(ms["dequant"], ms["fused"])
        tol = SLOW + max(sp.values())
        if ms["selected"] > best * (1 + tol):
            out.append(f"{tag}: selected {ms['selected']:.3f} ms vs best alternative {best:.3f} ms (> +{tol:.0%})")
        if err["selected"] > ERR_MULT * max(err["dequant"], err["fused"]):
            out.append(f"{tag}: error {err['selected']:.3g} vs {err['dequant']:.3g} / {err['fused']:.3g}")
    return out


def base_shows_defect(base: dict):
    d = base_defects(base)
    return bool(d), "; ".join(d[:6]) or "base never dequantized where bitsandbytes' fused path wins"


def head_is_fixed(head: dict):
    p = head_problems(head)
    return not p, "; ".join(p[:8]) or "head fuses exactly where bitsandbytes does, never slower"


def state_is_fixed(name: str, o: dict):
    return head_is_fixed(o)


def table(obs: dict) -> str:
    rows = ["| state | model | dtype | rows | bnb fuses | fused calls | selected ms | dequant ms | fused ms | spread | err sel |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name) or {}
        for c in o.get("cells") or []:
            picks = c["bnb_picks"]
            pk = "all" if _all(picks, True) else "none" if _all(picks, False) else f"{sum(bool(p) for p in picks)}/{len(picks)}"
            rows.append(f"| {name} | {c['model']} | {c['dtype']} | {c['rows']} | {pk} | {c['fused_calls']} | "
                        f"{c['ms']['selected']:.3f} | {c['ms']['dequant']:.3f} | {c['ms']['fused']:.3f} | "
                        f"{max(c['spread'].values()):.1%} | {c['err']['selected']:.3g} |")
    return "\n".join(rows)
