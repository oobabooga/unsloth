#!/usr/bin/env python3
"""G872 cell (one process): triton_kernels MXFP4 matmul_ogs on this GPU. Observes only, JSON via --out.
  selfcheck  zoo triton_kernels_compat._self_check with the torch.version.hip gate lifted, plus per (rows, expert) error
  train      GPT-OSS-20B expert shapes (E 32, hidden 2880, inter 2880, top 4): mxfp4_ogs_experts_forward fwd + bwd,
             native matmul_ogs forward vs the exact dequant forward (_ogs_native_training_ok forced False); output and
             grad parity, interleaved timing
  decode     no-grad forward at rows 1 / 8 / 64: mxfp4_ogs_moe op (matmul_ogs, what the gate unlocks) vs dequant forward
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True, type = Path)
ap.add_argument("--tokens", type = int, default = 1024)
ap.add_argument("--reps", type = int, default = 10)
args = ap.parse_args()
res: dict = {"stage": "import"}


def dump():
    args.out.write_text(json.dumps(res, indent = 2, default = str), encoding = "utf-8")


def stage(n):
    res["stage"] = n
    dump()


try:
    import unsloth  # noqa: F401
    import torch
    import unsloth_zoo
    from unsloth_zoo import triton_kernels_compat as compat
    from unsloth_zoo.temporary_patches import gpt_oss as G
    import importlib.metadata as md
    import triton
    res["versions"] = {"torch": torch.__version__, "hip": torch.version.hip, "triton": triton.__version__,
                       "arch": torch.cuda.get_device_properties(0).gcnArchName if torch.cuda.is_available() else None,
                       "unsloth_file": unsloth.__file__, "zoo_file": unsloth_zoo.__file__}
    try:
        res["versions"]["triton_kernels"] = md.version("triton_kernels")
    except Exception:
        res["versions"]["triton_kernels"] = None
    stage("backend")
    tk = compat.get_triton_kernels()
    res["tk_module"] = None if tk is None else getattr(tk, "__file__", tk.__name__)
    backend = compat.get_triton_kernels_backend()
    res["backend"] = repr(backend)
    if backend is None:
        raise RuntimeError("no triton_kernels backend")
    dev = torch.device("cuda", 0)
    res["gate_as_shipped"] = {"self_check": None, "matmul_ogs_available": None}
    try:
        res["gate_as_shipped"]["self_check"] = bool(compat._self_check(dev))
    except Exception as e:  # noqa: BLE001
        res["gate_as_shipped"]["self_check"] = repr(e)[:300]

    stage("selfcheck")
    hip = torch.version.hip
    sc: dict = {}
    try:
        torch.version.hip = None
        with torch.no_grad():
            sc["self_check_lifted"] = bool(compat._self_check(dev))
    except Exception as e:  # noqa: BLE001
        sc["self_check_lifted"] = False
        sc["error"] = repr(e)[:600]
        sc["traceback"] = traceback.format_exc()[-3000:]
    finally:
        torch.version.hip = hip
    # Same construction as _self_check, but every (rows, expert) error recorded.
    from unsloth_zoo.mxfp4_dequant import mxfp4_dequantize_torch
    errs = []
    try:
        with torch.no_grad():
            gen = torch.Generator(device = dev).manual_seed(0)
            E, N, K = 4, 256, 512
            blocks = torch.randint(0, 256, (E, N, K // 32, 16), dtype = torch.uint8, device = dev, generator = gen)
            scales = torch.randint(118, 128, (E, N, K // 32), dtype = torch.uint8, device = dev, generator = gen)
            want_w = mxfp4_dequantize_torch(blocks, scales, dtype = torch.float32)
            w, prec = compat.mxfp4_ogs_weight(blocks, scales)
            sc["layout"] = type(w.storage.layout).__name__
            for rows in (1, 8, 96):
                x = torch.randn(rows, K, device = dev, generator = gen).to(torch.bfloat16)
                for e in range(E):
                    logits = torch.full((rows, E), -1e4, device = dev)
                    logits[:, e] = 0
                    rd, ga, scx = backend.routing(logits, 1)
                    got = backend.matmul_ogs(x, w, None, rd, gather_indx = ga, scatter_indx = scx, precision_config = prec).float()
                    want = x.float() @ want_w[e].t()
                    errs.append({"rows": rows, "e": e, "max_abs": (got - want).abs().max().item(), "ref_max": want.abs().max().item()})
    except Exception as e:  # noqa: BLE001
        sc["detail_error"] = repr(e)[:600]
        sc["detail_traceback"] = traceback.format_exc()[-3000:]
    sc["errors"] = errs
    sc["worst_rel"] = max((r["max_abs"] / max(r["ref_max"], 1e-9) for r in errs), default = None)
    res["selfcheck"] = sc
    dump()

    stage("build")
    torch.manual_seed(0)
    E, H, I, TOPK = 32, 2880, 2880, 4

    def rnd_mx(n_out, n_in):
        b = torch.randint(0, 256, (E, n_out, n_in // 32, 16), dtype = torch.uint8, device = dev)
        s = torch.randint(118, 124, (E, n_out, n_in // 32), dtype = torch.uint8, device = dev)
        return b, s

    gu_b, gu_s = rnd_mx(2 * I, H)
    dn_b, dn_s = rnd_mx(H, I)

    class M:
        pass

    mod = M()
    mod.gate_up_proj, mod.gate_up_proj_precision_config = compat.mxfp4_ogs_weight(gu_b, gu_s)
    mod.down_proj, mod.down_proj_precision_config = compat.mxfp4_ogs_weight(dn_b, dn_s)
    mod.gate_up_proj_bias = torch.randn(E, 2 * I, device = dev) * 0.01  # fp32 as in transformers' Mxfp4GptOssExperts
    mod.down_proj_bias = torch.randn(E, H, device = dev) * 0.01
    mod.alpha, mod.limit = 1.702, 7.0
    res["train_layout"] = type(mod.gate_up_proj.storage.layout).__name__
    orig_ok = G._ogs_native_training_ok
    res["native_ok_as_shipped"] = bool(orig_ok(dev, backend))

    def set_native(flag):
        G._ogs_native_training_ok = orig_ok if flag else (lambda *a, **k: False)

    def step(T, grad):
        x = (torch.randn(T, H, device = dev, generator = torch.Generator(device = dev).manual_seed(T)) * 0.5).to(torch.bfloat16)
        logits = torch.randn(T, E, device = dev, generator = torch.Generator(device = dev).manual_seed(T + 1))
        rd, ga, scx = backend.routing(logits, TOPK)
        if grad:
            x.requires_grad_(True)
            out = G.mxfp4_ogs_experts_forward(mod, x, rd, ga, scx)
            gy = torch.ones_like(out) / out.numel() ** 0.5
            out.backward(gy)
            return out.detach().float(), x.grad.float()
        with torch.no_grad():
            return G.mxfp4_ogs_experts_forward(mod, x, rd, ga, scx).float(), None

    def ogs_op(T):
        x = (torch.randn(T, H, device = dev, generator = torch.Generator(device = dev).manual_seed(T)) * 0.5).to(torch.bfloat16)
        logits = torch.randn(T, E, device = dev, generator = torch.Generator(device = dev).manual_seed(T + 1))
        with torch.no_grad():
            return torch.ops.unsloth_zoo.mxfp4_ogs_moe(x, logits, TOPK, gu_b, gu_s, mod.gate_up_proj_bias.float(),
                                                      dn_b, dn_s, mod.down_proj_bias.float(), 1.702, 7.0).float()

    def rel(a, b):
        return ((a - b).abs().max() / b.abs().max().clamp_min(1e-9)).item()

    def timeit(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        return time.perf_counter() - t

    stage("train_parity")
    tr: dict = {}
    set_native(False)
    o_d, g_d = step(args.tokens, True)
    try:
        set_native(True)
        o_n, g_n = step(args.tokens, True)
        tr["out_rel"], tr["grad_x_rel"] = rel(o_n, o_d), rel(g_n, g_d)
        tr["finite"] = bool(torch.isfinite(o_n).all() and torch.isfinite(g_n).all())
    except Exception as e:  # noqa: BLE001
        tr["native_error"] = repr(e)[:600]
        tr["native_traceback"] = traceback.format_exc()[-3000:]
    res["train"] = tr
    dump()
    if "native_error" not in tr:
        stage("train_time")
        for fl in (False, True, False, True):
            set_native(fl)
            step(args.tokens, True)
        t = {"dequant": [], "native": []}
        for _ in range(args.reps):
            for fl, name in ((False, "dequant"), (True, "native")):
                set_native(fl)
                t[name].append(timeit(lambda: step(args.tokens, True)))
        tr["s_fwd_bwd"] = {k: {"median": statistics.median(v), "min": min(v), "max": max(v)} for k, v in t.items()}
        tr["native_speedup"] = tr["s_fwd_bwd"]["dequant"]["median"] / tr["s_fwd_bwd"]["native"]["median"] - 1
        dump()
    set_native(True)

    stage("decode")
    dc: dict = {}
    for T in (1, 8, 64, args.tokens):
        r: dict = {}
        set_native(False)
        ref, _ = step(T, False)
        try:
            got = ogs_op(T)
            r["ogs_rel"] = rel(got, ref)
            set_native(True)
            nat, _ = step(T, False)
            r["native_fwd_rel"] = rel(nat, ref)
            for _ in range(3):
                ogs_op(T)
                set_native(False)
                step(T, False)
            t = {"dequant": [], "ogs_op": []}
            for _ in range(args.reps):
                t["ogs_op"].append(timeit(lambda: ogs_op(T)))
                set_native(False)
                t["dequant"].append(timeit(lambda: step(T, False)))
            r["s"] = {k: statistics.median(v) for k, v in t.items()}
            r["ogs_speedup"] = r["s"]["dequant"] / r["s"]["ogs_op"] - 1
        except Exception as e:  # noqa: BLE001
            r["error"] = repr(e)[:600]
            r["traceback"] = traceback.format_exc()[-2000:]
        dc[str(T)] = r
        res["decode"] = dc
        dump()
    set_native(True)
    res["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 2**30
    stage("done")
except Exception as e:  # noqa: BLE001
    res["error"] = repr(e)[:800]
    res["traceback"] = traceback.format_exc()[-4000:]
    dump()
    sys.exit(0)
