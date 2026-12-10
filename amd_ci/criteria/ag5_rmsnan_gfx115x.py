#!/usr/bin/env python3
"""Criteria: narrow-row RMSNorm NaN on RDNA 3.5 APUs (gfx115x), base vs head (head = multirow gated off on gfx115x).

Differential. Base shows the defect when any stress call or packed SFT step is non-finite. Head is fixed when
every stress call is finite and matches the fp32 reference, every packed SFT loss is finite, and the head no
longer selects the narrow-row kernel at head_dim 128.
Gates: each cell imported its own state's unsloth, ran on gfx1151, finished; base selected the narrow-row kernel
(otherwise the base arm did not exercise it).
"""
from __future__ import annotations

import math

TITLE = "Unsloth narrow-row RMSNorm (Qwen3 q/k norm) NaN on gfx1151, base vs head with the gfx115x gate"
MODE = "differential"
NEEDS = ["rocm", "gpu", "windows"]
SFT = ("sft_pf_1", "sft_pf_2", "sft_pf_3", "sft_pf0")


def _cells(o):
    return (o or {}).get("cells") or {}


def _bad(o):
    c = _cells(o)
    stress = sum(v.get("nan_calls", 0) for v in ((c.get("stress") or {}).get("shapes") or {}).values())
    mism = sum(v.get("mismatch_calls", 0) for v in ((c.get("stress") or {}).get("shapes") or {}).values())
    sft = {k: [x for x in (c.get(k) or {}).get("losses") or [] if not math.isfinite(x)] for k in SFT}
    return stress, mism, {k: len(v) for k, v in sft.items()}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = str(o.get("checkout") or "<none>")
        for cell, r in _cells(o).items():
            f = str(r.get("unsloth_file") or "")
            out.append((f"{name}/{cell} imported the state's unsloth", bool(f) and f.startswith(ck), f or str(r.get("error"))[:300]))
            out.append((f"{name}/{cell} ran on gfx1151", str(r.get("arch") or "").startswith("gfx1151"), str(r.get("arch"))))
            out.append((f"{name}/{cell} finished", r.get("stage") == "done",
                        f"rc={r.get('rc')} {r.get('error') or ''} {str(r.get('log_tail') or '')[-300:]}"))
        out.append((f"{name} ran every cell", len(_cells(o)) == 5, str(sorted(_cells(o)))))
    b = (_cells(obs.get("base")).get("stress") or {}).get("multirow_settings_128")
    out.append(("base selects the narrow-row kernel at head_dim 128", bool(b), str(b)))
    return out


def table(obs):
    rows = ["| state | cell | multirow@128 | result | step s (median) |", "|---|---|---|---|---|"]
    for name in ("base", "head"):
        for cell, r in _cells(obs.get(name)).items():
            if cell == "stress":
                res = "; ".join(f"{k}: nan {v['nan_calls']}/{v['iters']}, mism {v['mismatch_calls']}, worst {v['worst_abs']:.3g}"
                                for k, v in (r.get("shapes") or {}).items())
                st = ""
            else:
                res = "losses " + ", ".join(f"{x:.4f}" for x in r.get("losses") or [])
                s = sorted((r.get("step_s") or [])[2:])
                st = f"{s[len(s) // 2]:.3f}" if s else ""
            rows.append(f"| {name} | {cell} | {r.get('multirow_settings_128')} | {res or r.get('error')} | {st} |")
    return "\n".join(rows)


def base_shows_defect(base):
    stress, mism, sft = _bad(base)
    hit = stress > 0 or any(sft[k] for k in SFT[:3])
    return hit, f"stress non-finite calls {stress}, mismatches {mism}, packed SFT non-finite losses {sft}"


def head_is_fixed(head):
    stress, mism, sft = _bad(head)
    m = (_cells(head).get("stress") or {}).get("multirow_settings_128")
    ok = stress == 0 and mism == 0 and not any(sft.values()) and not m
    return ok, f"stress non-finite {stress}, mismatches {mism}, SFT non-finite {sft}, multirow@128 {m}"
