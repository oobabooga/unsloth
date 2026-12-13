#!/usr/bin/env python3
"""Criteria: Studio's long INT8 attention check on gfx1151, base versus head (studio commit ae3972a500, the EVEN_K
long binary held to the fp32 accuracy bars). Judges probes/i8long_check_probe.py.

Regression when, in any cell where the card has a long variant (bf16 / fp16, head dim 128), head's `_long_check` is not
ok while base's is, or head's aligned_cos / aligned_rel_l1 / aligned_sharp_cos miss MIN_COSINE / MAX_REL_L1 /
MIN_SHARP_COSINE. Wall times are informational (shared GPU).
"""

from __future__ import annotations

TITLE = "gfx1151: long INT8 attention check (_long_check) base versus head"
MODE = "regression"
NEEDS = ["gpu", "rocm", "linux"]

LONG = ("bf16/hd128", "fp16/hd128")


def _one(x, n = 200):
    return str(x or "").replace("\n", " ").replace("|", "/")[:n]


def _cell(o, k):
    return ((o or {}).get("cells") or {}).get(k) or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        out.append((f"{name}: probe ran", not o.get("error") and o.get("rc") == 0,
                    f"rc {o.get('rc')}, {_one(o.get('error'))}"))
        out.append((f"{name}: gfx1151 ROCm", str(o.get("arch", "")).startswith("gfx1151") and bool(o.get("hip")),
                    f"arch {o.get('arch')}, hip {o.get('hip')}"))
        out.append((f"{name}: module from this checkout", bool(o.get("module_from_checkout")), _one(o.get("module_file"))))
        for k in LONG:
            c = _cell(o, k)
            out.append((f"{name}: {k} long check ran on triton", c.get("impl") == "triton" and c.get("found") is not None
                        and not c.get("error"), f"impl {c.get('impl')}, {_one(c.get('error'))}"))
    out.append(("head carries the aligned bars, base does not",
                bool((obs.get("head") or {}).get("has_aligned_bars")) and not (obs.get("base") or {}).get("has_aligned_bars"), ""))
    return out


def head_is_worse(base, head):
    bars = head.get("bars") or {}
    bad = []
    for k in LONG:
        b, h = _cell(base, k).get("found") or {}, _cell(head, k).get("found") or {}
        if h.get("ok") is not True or b.get("ok") is not True:
            bad.append(f"{k}: base ok {b.get('ok')}, head ok {h.get('ok')}")
        if not (h.get("aligned_cos", 0) >= bars.get("MIN_COSINE", 1)
                and h.get("aligned_rel_l1", 9) <= bars.get("MAX_REL_L1", 0)
                and h.get("aligned_sharp_cos", 0) >= bars.get("MIN_SHARP_COSINE", 1)):
            bad.append(f"{k}: head aligned {h.get('aligned_cos')}/{h.get('aligned_rel_l1')}/{h.get('aligned_sharp_cos')}")
    return bool(bad), "; ".join(bad) or "head ok == base ok == True, head aligned metrics inside the bars"


def table(obs):
    lines = ["| state | cell | ok | cos | rel_l1 | sharp_cos | aligned cos / rel_l1 / sharp | vblk_equal | cold s | warm median s |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for st in ("base", "head"):
        o = obs.get(st) or {}
        for k, c in sorted((o.get("cells") or {}).items()):
            f = c.get("found") or {}
            pa = c.get("probe_aligned") or {}
            al = (f"{f.get('aligned_cos')} / {f.get('aligned_rel_l1')} / {f.get('aligned_sharp_cos')}"
                  if "aligned_cos" in f else f"(probe) {pa.get('cos')} / {pa.get('rel_l1')} / {pa.get('sharp_cos')}")
            lines.append(f"| {st} | {k} | {f.get('ok')} | {f.get('cos')} | {f.get('rel_l1')} | {f.get('sharp_cos')} | "
                         f"{al} | {f.get('vblk_equal')} | {c.get('cold_s')} | {c.get('warm_median_s')} |")
    return "\n".join(lines)
