#!/usr/bin/env python3
"""Criteria for probes/ogs_decode_probe.py: base refuses matmul_ogs on gfx1151 (no launch even with the fused
decode off), head passes the self-check and the forced matmul_ogs decode launches and matches the dequantized
experts. Every mode at head must stay finite and within REL_TOL."""

from __future__ import annotations

TITLE = "MXFP4 matmul_ogs decode on gfx1151, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]
REL_TOL = 2e-2


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran", not o.get("error") and o.get("_probe_rc") in (None, 0),
                    str(o.get("error") or o.get("_probe_rc"))))
        out.append((f"{name}: ROCm torch", bool(o.get("hip")), str(o.get("hip"))))
        out.append((f"{name}: gfx1151", "gfx1151" in str(o.get("arch")), str(o.get("arch"))))
        out.append((f"{name}: triton_kernels resolved", bool(o.get("tk_backend")),
                    f"{o.get('tk_backend')} ({o.get('tk_install')}; {o.get('tk_install_errors')})"))
        ref = (o.get("modes") or {}).get("fused_off_ogs_off") or {}
        ok = not ref.get("error") and ref.get("finite") and all(v < REL_TOL for v in (ref.get("rel_err") or {"x": 1}).values())
        out.append((f"{name}: dequant control matches the reference", bool(ok), str(ref.get("rel_err") or ref.get("error"))))
    return out


def _fmt(m):
    if not m:
        return "-"
    if m.get("error"):
        return "error: " + m["error"][:80]
    t = m.get("times") or {}
    e = m.get("rel_err") or {}
    ts = "/".join(f"{t[k]['median_ms']:.2f}" for k in sorted(t, key = int))
    es = max(e.values()) if e else None
    return f"ogs launches {m.get('ogs_launches')}, max rel err {es:.4f}, ms (1/8/64 tok) {ts}"


def table(obs):
    states = _states(obs)
    names = list(states)
    rows = ["| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key in ("torch", "triton", "tk_backend", "matmul_ogs_available", "fused_decode_enabled"):
        rows.append(f"| {key} | " + " | ".join(str(o.get(key)) for o in states.values()) + " |")
    for mode in ("auto", "ogs_forced", "fused_off", "fused_off_ogs_off"):
        rows.append(f"| {mode} | " + " | ".join(_fmt((o.get("modes") or {}).get(mode)) for o in states.values()) + " |")
    return "\n".join(rows)


def base_shows_defect(base):
    m = (base.get("modes") or {}).get("ogs_forced") or {}
    if base.get("matmul_ogs_available") is False and m.get("ogs_launches") == 0 and not m.get("error"):
        return True, "base: matmul_ogs_available False on gfx1151, forced matmul_ogs decode launches nothing"
    return False, f"base: available={base.get('matmul_ogs_available')}, forced launches={m.get('ogs_launches')}"


def head_is_fixed(head):
    bad = []
    if head.get("matmul_ogs_available") is not True:
        bad.append(f"matmul_ogs_available={head.get('matmul_ogs_available')}")
    modes = head.get("modes") or {}
    f = modes.get("ogs_forced") or {}
    if not f.get("ogs_launches"):
        bad.append(f"forced matmul_ogs launched {f.get('ogs_launches')}")
    for name, m in modes.items():
        errs = (m.get("rel_err") or {}).values()
        if m.get("error") or not m.get("finite") or not errs or max(errs) >= REL_TOL:
            bad.append(f"{name}: {m.get('error') or m.get('rel_err')}")
    return (not bad), ("; ".join(bad) or "head runs matmul_ogs on gfx1151 and every mode matches the reference")


def state_is_fixed(name, obs):
    return head_is_fixed(obs)
