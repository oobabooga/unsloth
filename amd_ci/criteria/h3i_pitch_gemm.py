#!/usr/bin/env python3
"""Criteria for probes/h3i_pitch_gemm_probe.py (r33 I-6de20c8e, gfx1151). Rules fixed before the run:
  * gates: gfx1151; both states measured every shape;
  * REGRESSION when any padded GEMM output differs from the contiguous one (torch.equal) in either state;
  * timing is reported, not gated here: per M, the H3-Image resident block (fused to_qkv + to_out + ff.net.0 +
    ff.net.2) padded / contiguous ratio per state; the base and head states run the same code, so their spread is
    the A/A band. The report decides the 5% kill line from these numbers.
"""

from __future__ import annotations

TITLE = "gfx1151 r33 I-6de20c8e: H3-Image block GEMMs, contiguous vs K+64 row pitch (bf16)"
MODE = "regression"
NEEDS = ["gpu", "rocm", "exclusive_gpu", "windows", "nvidia", "multi_gpu"]
BLOCK = ("to_qkv_fused", "to_out", "ff_net0", "ff_net2")
MS = (1280, 4352)


def gates(obs: dict) -> list:
    out = []
    arch = str(((obs.get("head") or {}).get("env") or {}).get("arch") or "")
    out.append(("gfx1151", arch.startswith("gfx1151"), arch))
    for s in ("base", "head"):
        o = obs.get(s) or {}
        g = o.get("gemm") or {}
        out.append((f"{s}: every shape measured", bool(o.get("done")) and len(g) == 10,
                    str(o.get("error") or len(g))[:600]))
    return out


def block(o: dict, m: int):
    g = o.get("gemm") or {}
    try:
        c = sum(g[f"{n}@M{m}"]["contig_med"] for n in BLOCK)
        p = sum(g[f"{n}@M{m}"]["padded_med"] for n in BLOCK)
    except KeyError:
        return None
    return round(c, 3), round(p, 3), round(p / c, 4)


def head_is_worse(base: dict, head: dict) -> tuple:
    bad = [f"{s}:{k}" for s, o in (("base", base), ("head", head)) for k, r in (o.get("gemm") or {}).items()
           if not r.get("equal")]
    lines = [f"M{m}: block ms contig/padded/ratio base {block(base, m)} head {block(head, m)}" for m in MS]
    if bad:
        lines.insert(0, f"padded output differs: {bad}")
    return bool(bad), " ; ".join(lines)


def table(obs: dict) -> str:
    L = []
    for s in ("base", "head"):
        o = obs.get(s) or {}
        L.append(f"{s} env {o.get('env')}")
        for k, r in (o.get("gemm") or {}).items():
            L.append(f"  {k:22s} contig {r['contig_med']:8.3f} padded {r['padded_med']:8.3f} "
                     f"ratio {r['padded_med'] / r['contig_med']:.4f} equal {r['equal']} "
                     f"spread c {min(r['contig_ms'])}-{max(r['contig_ms'])} p {min(r['padded_ms'])}-{max(r['padded_ms'])}")
        for m in MS:
            L.append(f"  block M{m}: {block(o, m)}")
        if o.get("error"):
            L.append(f"  error {o['error'][-1500:]}")
    return "```\n" + "\n".join(L) + "\n```"
