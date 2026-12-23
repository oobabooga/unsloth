#!/usr/bin/env python3
"""Criteria: does bf16 still work on the AMD GPU at the head, as it did at the base?

Pairs with probes/bf16_probe.py. Judged on what was computed, never on what torch claims:
  - the matmul output is torch.bfloat16, on the GPU, finite, within MATMUL_TOL of the fp32 product;
  - the tiny LoRA step is finite in bf16 and fp32, lowers the loss in both, and the bf16 loss / grads
    sit within LOSS_TOL / GRAD_TOL of fp32 from the same seed;
  - unsloth (when the checkout ships it, or the probe was asked to require it) imports from THIS
    checkout and says is_bfloat16_supported() is True.

Gates (INCONCLUSIVE when they fail): both states ran a ROCm torch (torch.version.hip set) on a visible
gfx1151 device, and the BASE passes every bf16 check. A base that already fails says the host or the
setup is broken, and "head no worse than a broken base" would be a green tick for nothing.
"""

from __future__ import annotations

import math
from pathlib import Path

TITLE = "bf16 on gfx1151 (matmul, tiny LoRA step, unsloth), base versus head"
MODE = "regression"
NEEDS = ["rocm", "gpu"]

EXPECT_ARCH = "gfx1151"
MATMUL_TOL = 2e-2     # bf16 has an 8-bit mantissa: ~0.4% per input, a 256-term dot product stays well under 2%
LOSS_TOL = 5e-2
GRAD_TOL = 1e-1


def within(value, tol: float) -> bool:
    """A real, finite, non-negative number at or under tol: a missing value or NaN never passes."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) \
        and 0 <= value <= tol


def environment_problems(o: dict, expect_arch: str = EXPECT_ARCH) -> list[str]:
    """The host/setup half: no ROCm torch or no gfx1151 device means nothing below is about bf16."""
    if not o:
        return ["no observation"]
    if o.get("_missing_output") or o.get("_parse_error"):
        return [f"probe wrote no usable JSON (rc {o.get('_probe_rc')})"]
    if o.get("_probe_rc") not in (None, 0):
        # A probe that wrote its payload and then failed (a crash in teardown, a late assertion) is not evidence.
        return [f"bf16 probe exited {o['_probe_rc']}"]
    if o.get("torch_error"):
        return [f"torch did not import: {o['torch_error']}"]
    out = []
    if not o.get("hip"):
        out.append(f"torch {o.get('torch')} is not a ROCm build (torch.version.hip is empty)")
    if not o.get("gpu_available"):
        out.append("no HIP device visible (torch.cuda.is_available() is False)")
    elif expect_arch and expect_arch not in str(o.get("arch") or ""):
        out.append(f"device arch {o.get('arch')!r} is not {expect_arch}")
    return out


def bf16_problems(o: dict) -> list[str]:
    out = []
    m = o.get("matmul") or {}
    if o.get("matmul_error"):
        out.append(f"bf16 matmul raised {o['matmul_error']}")
    elif m:
        if m.get("dtype") != "torch.bfloat16":
            out.append(f"bf16 matmul returned {m.get('dtype')}")
        if not str(m.get("device", "")).startswith("cuda"):
            out.append(f"bf16 matmul ran on {m.get('device')}, not the GPU")
        if not m.get("finite"):
            out.append("bf16 matmul produced non-finite values")
        elif not within(m.get("rel_err_vs_fp32"), MATMUL_TOL):
            out.append(f"bf16 matmul error vs fp32 is {m.get('rel_err_vs_fp32')!r} (missing, NaN or > {MATMUL_TOL})")
    else:
        out.append("no bf16 matmul observation")
    if o.get("lora_error"):
        out.append(f"LoRA step raised {o['lora_error']}")
    else:
        lb, lf = o.get("lora_bf16") or {}, o.get("lora_fp32") or {}
        if not lb or not lf:
            out.append("no LoRA step observation")
        else:
            if lb.get("param_dtype") != "torch.bfloat16":
                out.append(f"LoRA parameters were {lb.get('param_dtype')}, not bf16")
            for name, s in (("bf16", lb), ("fp32", lf)):
                if not s.get("finite"):
                    out.append(f"{name} LoRA loss is not finite ({s.get('loss0')}, {s.get('loss1')})")
                elif not s.get("loss1", 0) < s.get("loss0", 0):
                    out.append(f"{name} LoRA step did not lower the loss ({s['loss0']:.5g} -> {s['loss1']:.5g})")
            gap, ggap = o.get("lora_loss_rel_gap"), o.get("lora_grad_rel_gap")
            if not within(gap, LOSS_TOL):
                out.append(f"bf16 LoRA loss gap vs fp32 is {gap!r} (missing, NaN or > {LOSS_TOL})")
            if not within(ggap, GRAD_TOL):
                out.append(f"bf16 LoRA grad gap vs fp32 is {ggap!r} (missing, NaN or > {GRAD_TOL})")
    return out


def unsloth_problems(o: dict) -> list[str]:
    if o.get("unsloth_mode") == "skip" or not (o.get("require_unsloth") or o.get("checkout_ships_unsloth")):
        return []
    if o.get("unsloth_error"):
        return [f"import unsloth failed: {o['unsloth_error']}"]
    out = []
    f, co = o.get("unsloth_file"), o.get("checkout")
    if o.get("checkout_ships_unsloth") and f and co:
        try:
            Path(f).resolve().relative_to(Path(co).resolve())
        except ValueError:
            out.append(f"unsloth imported from {f}, not from this checkout {co} (another tree leaked in)")
    if o.get("unsloth_bf16_supported") is not True:
        out.append(f"unsloth.is_bfloat16_supported() returned {o.get('unsloth_bf16_supported')}")
    return out


def problems(o: dict) -> list[str]:
    env = environment_problems(o)
    return env if env else bf16_problems(o) + unsloth_problems(o)


def gates(obs: dict) -> list[tuple[str, bool, str]]:
    out = []
    for name in ("base", "head"):
        env = environment_problems(obs.get(name) or {})
        o = obs.get(name) or {}
        out.append((f"{name}: ROCm torch on a visible {EXPECT_ARCH}", not env,
                    "; ".join(env) or f"torch {o.get('torch')} hip {o.get('hip')} {o.get('arch')}"))
    base = obs.get("base") or {}
    if not environment_problems(base):
        bp = bf16_problems(base) + unsloth_problems(base)
        out.append(("base passes every bf16 check (else the setup, not the PR, is broken)", not bp,
                    "; ".join(bp) or "ok"))
    return out


def table(obs: dict) -> str:
    rows = ["| state | torch | arch | matmul rel err | LoRA loss bf16 / fp32 | unsloth bf16 | problems |",
            "|---|---|---|---|---|---|---|"]
    for name in ("base", "head", "merge"):
        o = obs.get(name)
        if not o:
            continue
        m = o.get("matmul") or {}
        lb, lf = o.get("lora_bf16") or {}, o.get("lora_fp32") or {}
        err = m.get("rel_err_vs_fp32")
        rows.append(f"| {name} | {o.get('torch')} | {o.get('arch')} | "
                    f"{'-' if err is None else f'{err:.2e}'} | {lb.get('loss0', '-')} / {lf.get('loss0', '-')} | "
                    f"{o.get('unsloth_bf16_supported', '-')} | {'; '.join(problems(o)) or 'none'} |")
    return "\n".join(rows)


def head_is_worse(base: dict, head: dict) -> tuple[bool, str]:
    hp = problems(head)
    if hp:
        return True, "head: " + "; ".join(hp)
    return False, "bf16 matmul, the LoRA step and unsloth's bf16 check pass at base and head"


def state_is_fixed(name: str, o: dict):
    p = problems(o)
    return (not p, "; ".join(p))
