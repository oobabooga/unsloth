#!/usr/bin/env python3
"""Criteria (diagnostic): ROCG block CUDA graph auto mode on ROCm, per-cell step time / peak / losses / auto state.

Gates: each state's cells imported that state's unsloth and ran on a HIP torch. The run is DIAGNOSTIC: the
per-state observations are the evidence, read by hand.
"""
from __future__ import annotations

import os

TITLE = "ROCG: block CUDA graph auto mode on ROCm gfx1151 (base vs head)"
MODE = "regression"
DIAGNOSTIC = True
NEEDS = ["rocm", "gpu", "nvidia"]


def _norm(p):
    return os.path.normcase(os.path.normpath(str(p or "")))


def _cells(o):
    return (o or {}).get("cells") or {}


def gates(obs):
    out = []
    for name in ("base", "head"):
        o = obs.get(name) or {}
        ck = _norm(o.get("checkout"))
        cells = _cells(o)
        uf = {str(c.get("unsloth_file")) for c in cells.values() if c.get("unsloth_file")}
        out.append((f"{name} cells imported the state's unsloth", bool(uf) and all(_norm(f).startswith(ck) for f in uf),
                    ", ".join(sorted(uf))[:300] or "no cells"))
        hips = {str((c.get("versions") or {}).get("hip")) for c in cells.values() if c.get("versions")}
        out.append((f"{name} ran on a HIP torch", bool(hips) and "None" not in hips, ", ".join(sorted(hips))))
    return out


def _done(c):
    return c.get("stage") == "done" and c.get("ok") is True and not c.get("error")


def head_is_worse(base, head):
    why = []
    for k, b in _cells(base).items():
        h = _cells(head).get(k) or {}
        if _done(b) and not _done(h):
            why.append(f"{k}: base finished, head {h.get('error') or h.get('stage') or 'missing'}"[:300])
    return bool(why), "; ".join(why) or "no head-only cell failure"


def _fmt(c):
    if not c:
        return "-"
    if not _done(c):
        return f"ERR {str(c.get('error') or c.get('stage'))[:200]}"
    a = ((c.get("block") or {}).get("auto") or {})
    bits = [f"med {c.get('median_step_s', 0):.4f}s", f"peak {c.get('peak_alloc_mib', 0):.0f}/{c.get('peak_reserved_mib', 0):.0f} MiB"]
    ls = c.get("losses") or []
    if ls:
        bits.append(f"loss0 {ls[0]:.6f} lossN {ls[-1]:.6f}")
    bits.append(f"auto {a.get('phase')} why={str(a.get('why'))[:80]} ratio={a.get('ratio')}")
    bits.append(f"built {(c.get('block') or {}).get('built')}")
    bits.append(f"torch {(c.get('versions') or {}).get('torch')}")
    m = c.get("moe")
    if m:
        bits.append(f"moe backend={m.get('backend')} kb={m.get('keep_base_stats')} outside={m.get('outside_modules')} "
                    f"expert_lora={m.get('expert_lora_params')}")
    return "; ".join(bits)


def table(obs):
    names = sorted({k for o in obs.values() if isinstance(o, dict) for k in _cells(o)})
    rows = ["| cell | " + " | ".join(s for s in obs) + " |", "|---|" + "---|" * len(obs)]
    for n in names:
        rows.append(f"| {n} | " + " | ".join(_fmt(_cells(o).get(n)).replace("|", "/") for o in obs.values()) + " |")
    for s, o in obs.items():
        for key in sorted(k for k in (o or {}) if str(k).startswith("pytest_")):
            p = o[key]
            rows.append(f"\n{s} {key}: passed={p.get('n_passed')} failed={p.get('n_failed')} "
                        f"skipped={p.get('n_skipped')} failed_ids={p.get('failed')}")
    return "\n".join(rows)
