#!/usr/bin/env python3
"""Criteria for probes/sr_subnormal_probe.py: at the base, 4-bit AdamW with ~1e-19 gradients (subnormal v) at
lr = 0 must corrupt weights (NaN on gfx1151 Triton 3.6); at the head, no weight may change, the 4-bit kernels must
have run, the bf16 SR one-pass step must leave weights unchanged, and sqrt_rn must be bit exact."""

from __future__ import annotations

TITLE = "Subnormal exp_avg_sq: 4-bit AdamW and bf16 SR kernels, base versus head"
MODE = "differential"
NEEDS = ["rocm", "gpu"]


def _states(obs):
    return {k: v for k, v in obs.items() if not k.startswith("_")}


def gates(obs):
    out = []
    for name, o in _states(obs).items():
        out.append((f"{name}: probe ran without error", not o.get("error"), str(o.get("error", "ok"))[-300:]))
        out.append((f"{name}: ROCm torch on a GPU", bool(o.get("torch_hip")) and bool(o.get("gpu")),
                    f"hip={o.get('torch_hip')} arch={o.get('arch')} triton={o.get('triton')}"))
        out.append((f"{name}: 4-bit AdamW kernels ran", (o.get("a4_kernel_calls") or 0) > 0,
                    f"kernel_calls={o.get('a4_kernel_calls')}"))
        out.append((f"{name}: imported its own checkout", "adamw_4bit_file" in o, str(o.get("adamw_4bit_file"))))
    return out


def table(obs):
    keys = ["triton", "arch", "a4_kernel_calls", "a4_nonfinite", "a4_changed", "sr_triton_ok", "sr_adamw_changed",
            "sqrt_rn_mismatch", "sqrt_rn_mismatch_subnormal", "sqrt_nonfinite", "sqrt_max_rel_err_normal"]
    st = _states(obs)
    rows = ["| field | " + " | ".join(st) + " |", "|---|" + "---|" * len(st)]
    for k in keys:
        rows.append(f"| {k} | " + " | ".join(str(o.get(k)) for o in st.values()) + " |")
    return "\n".join(rows)


def base_shows_defect(base):
    return any(base.get("a4_nonfinite") or []) or any(base.get("a4_changed") or [])


def head_is_fixed(head):
    return (
        not head.get("error")
        and (head.get("a4_kernel_calls") or 0) > 0
        and not any(head.get("a4_nonfinite") or [1])
        and not any(head.get("a4_changed") or [1])
        and head.get("sr_adamw_changed") == 0
        and head.get("sqrt_rn_mismatch") == 0
        and head.get("sqrt_nonfinite") == 0
    )
