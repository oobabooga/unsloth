#!/usr/bin/env python3
"""Criteria for probes/krea2_shared_rotq_probe.py (unslothai/unsloth#23482).

Defect (base): every RDNA W8A8 Linear runs its own rdna.rotq, so rotq calls == GEMM calls.
Fixed (head): per block Q/K/V/gate share one rotq and SwiGLU gate/up share one, so rotq is exactly half the GEMM
count (8 GEMMs -> 4 rotq per block), the GEMM count is unchanged, the kill switch restores one rotq per GEMM,
and default, repeat and kill-switch outputs are bit-identical.
Gates: ROCm torch on gfx1151, every quantised Linear armed on the RDNA kernels, and base and head outputs
bit-identical (default and kill switch), so the dedup changes no output byte across trees.
"""

from __future__ import annotations

TITLE = "Krea-2 shared RDNA rotq on gfx1151: call counts and bit identity, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def _env(o: dict) -> list[str]:
    if not o:
        return ["no observation"]
    if o.get("_missing_output") or o.get("_parse_error"):
        return [f"probe wrote no usable JSON (rc {o.get('_probe_rc')})"]
    if o.get("error"):
        return ["probe error: " + o["error"].strip().splitlines()[-1]]
    out = []
    if not o.get("hip"):
        out.append("not a ROCm torch")
    if "gfx1151" not in str(o.get("arch") or ""):
        out.append(f"arch {o.get('arch')!r}")
    if not o.get("linears") or o.get("linears_rdna") != o.get("linears"):
        out.append(f"RDNA armed on {o.get('linears_rdna')} of {o.get('linears')} Linears")
    runs = o.get("runs") or {}
    for k in ("killswitch", "default", "default_repeat"):
        r = runs.get(k)
        if not r or not r.get("mm") or not r.get("finite"):
            out.append(f"{k}: no finite GEMM run")
    return out


def gates(obs: dict):
    out = []
    for n in ("base", "head"):
        p = _env(obs.get(n) or {})
        out.append((f"{n} ran on gfx1151 RDNA kernels", not p, "; ".join(p) or "ok"))
    b, h = obs.get("base") or {}, obs.get("head") or {}
    for k in ("default", "killswitch"):
        bh = ((b.get("runs") or {}).get(k) or {}).get("hashes")
        hh = ((h.get("runs") or {}).get(k) or {}).get("hashes")
        out.append((f"{k} output bit-identical base vs head", bool(bh) and bh == hh, f"base {bh} head {hh}"))
    return out


def table(obs: dict) -> str:
    rows = ["| state | mode | rotq | w8a8_mm | proc flag | hashes |", "|---|---|---|---|---|---|"]
    for n, o in obs.items():
        if n.startswith("_") or not isinstance(o, dict):
            continue
        for k, r in (o.get("runs") or {}).items():
            rows.append(f"| {n} | {k} | {r.get('rotq')} | {r.get('mm')} | {r.get('proc_flag')} | "
                        f"{[x[:12] for x in r.get('hashes', [])]} |")
    return "\n".join(rows)


def base_shows_defect(o: dict):
    r = (o.get("runs") or {}).get("default") or {}
    return (bool(r.get("mm")) and r.get("rotq") == r.get("mm"), f"rotq {r.get('rotq')} mm {r.get('mm')}")


def head_is_fixed(o: dict):
    runs = o.get("runs") or {}
    d, rep, ks = runs.get("default") or {}, runs.get("default_repeat") or {}, runs.get("killswitch") or {}
    why = []
    if not d.get("mm") or d.get("rotq") * 2 != d.get("mm"):
        why.append(f"default rotq {d.get('rotq')} is not half of mm {d.get('mm')}")
    if ks.get("rotq") != ks.get("mm") or ks.get("mm") != d.get("mm"):
        why.append(f"kill switch rotq {ks.get('rotq')} mm {ks.get('mm')} (default mm {d.get('mm')})")
    if not d.get("hashes") or not (d.get("hashes") == rep.get("hashes") == ks.get("hashes")):
        why.append("default / repeat / kill switch outputs differ")
    return (not why, "; ".join(why) or "rotq halved, kill switch restores it, outputs bit-identical")


def state_is_fixed(name: str, o: dict):
    return head_is_fixed(o)
