#!/usr/bin/env python3
"""Criteria: the kept-set head-gradient blocks skip aten::mm.dtype on ROCm (base uses it), grads match dense."""
TITLE = "GRPO kept-set head gradient on ROCm: aten::mm.dtype in the blocks, grads vs dense"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def _correct(o):
    cases = o.get("cases") or {}
    return len(cases) == 2 and all(
        c["sparse_sparse_calls"] > 0 and c["dense_sparse_calls"] == 0 and c["finite"]
        and c["max_abs_diff"] <= 1e-2 * max(c["dense_absmax"], 1e-6) + 1e-4 for c in cases.values())


def gates(obs):
    out = []
    for n, o in _states(obs).items():
        out.append((f"{n}: probe ran", not o.get("error") and bool(o.get("cases")), str(o.get("error", ""))[-300:]))
        out.append((f"{n}: ROCm torch on gfx1151", bool(o.get("hip")) and "gfx1151" in str(o.get("arch")), f"{o.get('torch')} {o.get('arch')}"))
        out.append((f"{n}: zoo imported from its checkout", bool(o.get("zoo_from_checkout")), str(o.get("zoo_file"))))
        out.append((f"{n}: sparse path engaged, grads match dense", _correct(o), ""))
    return out


def table(obs):
    rows = ["| state | dtype | sparse mm.dtype calls | max diff vs dense | sparse bwd ms | dense bwd ms |", "|---|---|---|---|---|---|"]
    for n, o in _states(obs).items():
        for dt, c in (o.get("cases") or {}).items():
            rows.append(f"| {n} | {dt} | {c['sparse_mm_dtype_calls']} | {c['max_abs_diff']:.3g} | {c['sparse_bwd_ms']:.2f} | {c['dense_bwd_ms']:.2f} |")
    return "\n".join(rows)


def base_shows_defect(base):
    cases = base.get("cases") or {}
    return bool(cases) and any(c["sparse_mm_dtype_calls"] > 0 for c in cases.values())


def head_is_fixed(head):
    cases = head.get("cases") or {}
    return _correct(head) and all(c["sparse_mm_dtype_calls"] == 0 for c in cases.values())
