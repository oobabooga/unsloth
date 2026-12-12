#!/usr/bin/env python3
"""Criteria: gfx11 float32 gated delta under fullgraph, at no extra peak memory.

Defect at the base: the compiled toy layer raises under fullgraph=True for float32.
Fixed at the head: float32 fullgraph runs finite, its peak (and the head's default-capture float32
peak) is no higher than the base's default-capture float32 peak plus TOL_MIB, per layout; bf16 peaks
(default and fullgraph) match the base within TOL_MIB.
"""

TITLE = "GDN float32 on gfx11: fullgraph works, peak memory no higher than main, bf16 unchanged"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
TOL_MIB = 1.0
LAYOUTS = ("dense", "packed")
_CTX = {"base": {}}


def _runs(o):
    return (o or {}).get("runs") or {}


def gates(obs):
    out = []
    for name, o in obs.items():
        if name.startswith("_"):
            continue
        ok = bool(o.get("hip")) and "gfx11" in str(o.get("arch") or "") and not o.get("setup_error")
        out.append((f"{name}: ROCm gfx11 and toy layer built", ok,
                    f"hip={o.get('hip')} arch={o.get('arch')} err={(o.get('setup_error') or '')[-300:]}"))
    base = obs.get("base") or {}
    _CTX["base"] = _runs(base)
    for lay in LAYOUTS:
        r = _runs(base).get(f"float32/{lay}/default") or {}
        out.append((f"base float32 {lay} default capture measured", "peak_mib" in r, str(r)[:300]))
        for cap in ("default", "fullgraph"):
            r = _runs(base).get(f"bfloat16/{lay}/{cap}") or {}
            out.append((f"base bf16 {lay} {cap} measured", "peak_mib" in r, str(r)[:300]))
    return out


def table(obs):
    rows = ["| state | run | peak MiB | step ms | error |", "|---|---|---|---|---|"]
    for name, o in obs.items():
        if name.startswith("_"):
            continue
        for key, r in sorted(_runs(o).items()):
            rows.append(f"| {name} | {key} | {r.get('peak_mib', '')} | {r.get('step_ms_median', '')} | "
                        f"{(r.get('error') or '')[:120]} |")
    return "\n".join(rows)


def base_shows_defect(base):
    runs = _runs(base)
    return all("error" in (runs.get(f"float32/{lay}/fullgraph") or {}) for lay in LAYOUTS)


def _fixed(o):
    runs, base = _runs(o), _CTX["base"]
    bad = []
    for lay in LAYOUTS:
        ref = (base.get(f"float32/{lay}/default") or {}).get("peak_mib")
        for cap in ("default", "fullgraph"):
            r = runs.get(f"float32/{lay}/{cap}") or {}
            if "peak_mib" not in r or not r.get("finite"):
                bad.append(f"float32 {lay} {cap}: {r.get('error') or 'no finite measurement'}")
            elif ref is None or r["peak_mib"] > ref + TOL_MIB:
                bad.append(f"float32 {lay} {cap} peak {r['peak_mib']} > base default {ref} + {TOL_MIB}")
            rb = runs.get(f"bfloat16/{lay}/{cap}") or {}
            bb = (base.get(f"bfloat16/{lay}/{cap}") or {}).get("peak_mib")
            if "peak_mib" not in rb or bb is None or abs(rb["peak_mib"] - bb) > TOL_MIB:
                bad.append(f"bf16 {lay} {cap} peak {rb.get('peak_mib')} vs base {bb}")
    return (not bad), "; ".join(bad)


def head_is_fixed(head):
    return _fixed(head)


def state_is_fixed(name, o):
    return _fixed(o)
