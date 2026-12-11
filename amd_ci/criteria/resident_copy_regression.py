#!/usr/bin/env python3
"""Criteria for probes/resident_copy_probe.py: on ROCm torch every arm copies the same values; head copies
resident tensors through a clone (UNSLOTH_ROCM_RESIDENT_COPY_STAGE=0 turns it off) and pins no less."""

from __future__ import annotations

TITLE = "ROCm resident group copy: clones, values and pinnable host memory, base versus head"
MODE = "regression"
NEEDS = ["gpu"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _ok(runs):
    return [r for r in runs if not r.get("error")]


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        runs = o.get("runs") or []
        ok = _ok(runs)
        out.append((f"{name}: every repeat ran", bool(runs) and len(ok) == len(runs),
                    "; ".join(str(r.get("error"))[:200] for r in runs if r.get("error")) or f"{len(ok)} ran"))
        out.append((f"{name}: ROCm torch", all(r.get("hip") for r in ok) and bool(ok), str([r.get("hip") for r in ok])))
        out.append((f"{name}: values equal the mapping", all(r.get("values_equal") for r in ok) and bool(ok), ""))
        out.append((f"{name}: groups made resident", all((r.get("kept_mib") or 0) > 1000 for r in ok) and bool(ok),
                    str([r.get("kept_mib") for r in ok])))
    return out


def table(obs):
    rows = ["| state | arm | kept MiB | copy s | clones | pinned GiB | pin error | MemAvailable after copy / end | out sum |",
            "|---|---|---|---|---|---|---|---|---|"]
    for name, o in _states(obs).items():
        for arm in ("runs", "control_env0"):
            for r in o.get(arm) or []:
                if r.get("error"):
                    rows.append(f"| {name} | {arm} | error: {str(r['error'])[:120]} |||||||")
                    continue
                rows.append(f"| {name} | {arm} | {r.get('kept_mib')} | {r.get('copy_s')} | {r.get('clones')} | "
                            f"{r.get('pinned_gib')} | {r.get('pin_error') or ''} | {r.get('avail_after_copy_gib')} / "
                            f"{r.get('avail_at_end_gib')} | {r.get('out_sum')} |")
    return "\n".join(rows)


def head_is_worse(base, head):
    b, h = _ok(base.get("runs") or []), _ok(head.get("runs") or [])
    if not b or not h:
        return True, "a state has no successful repeat"
    bad = []
    if {r.get("out_sum") for r in h} != {r.get("out_sum") for r in b}:
        bad.append(f"outputs differ: base {[r.get('out_sum') for r in b]} head {[r.get('out_sum') for r in h]}")
    if min(r.get("pinned_gib") or 0 for r in h) < min(r.get("pinned_gib") or 0 for r in b) - 1:
        bad.append("head pins less host memory than base")
    if not all((r.get("clones") or 0) > 0 for r in h):
        bad.append("head never cloned on ROCm")
    ctl = _ok(head.get("control_env0") or [])
    if not ctl or any(r.get("clones") for r in ctl):
        bad.append("UNSLOTH_ROCM_RESIDENT_COPY_STAGE=0 did not turn the clone off")
    if bad:
        return True, "; ".join(bad)
    return False, "head clones on ROCm, same outputs, pins no less than base, the env switch turns it off"
