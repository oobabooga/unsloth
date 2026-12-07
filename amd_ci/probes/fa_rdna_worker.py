#!/usr/bin/env python3
"""One arm of the flash-attn Triton AMD RDNA-classification microbench, in its own process (the backend fixes its
configs at import, so every arm needs a fresh interpreter). Writes JSON to --out, never stdout.

Arms:
  stock        plain `import flash_attn` with the Triton AMD switch on: what the pinned backend does by itself
  rdna_forced  the probe's own import hook adds gfx1151 to the backend's RDNA_ARCHS before it reads it
  cfg32        stock arch family, but the RDNA block config (32x32) via FLASH_ATTENTION_FWD_TRITON_AMD_CONFIG_JSON
  studio       the checkout's own Studio entry (`import core.inference`, which runs its ROCm env setup), then flash_attn
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.abc
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
UTILS = "flash_attn.flash_attn_triton_amd.utils"


class _ForceLoader(importlib.abc.Loader):
    def __init__(self, loader):
        self._loader = loader

    def create_module(self, spec):
        return self._loader.create_module(spec)

    def exec_module(self, module):
        self._loader.exec_module(module)
        module.RDNA_ARCHS = frozenset(module.RDNA_ARCHS) | {"gfx1151"}

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _ForceFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target = None):
        if fullname != UTILS:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(fullname, path, target)
            if spec is not None:
                spec.loader = _ForceLoader(spec.loader)
                return spec
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--heads", type = int, default = 24)
    ap.add_argument("--head-dim", type = int, default = 128)
    ap.add_argument("--tokens", default = "4096,16384")
    ap.add_argument("--bwd-tokens", default = "4096")
    ap.add_argument("--iters", type = int, default = 10)
    ap.add_argument("--accuracy", action = "store_true", help = "also compare against an fp32 math reference")
    args = ap.parse_args()
    res: dict = {"arm": args.arm, "cells": []}

    def flush():
        args.out.write_text(json.dumps(res, indent = 2), encoding = "utf-8")

    try:
        arm = args.arm.split("#")[0]
        if arm == "studio":
            sys.path.insert(0, str(args.checkout / "studio" / "backend"))
            import core.inference  # noqa: F401 - the Studio worker entry: ROCm env + flash-attn setup
            import utils.rocm_flash_attn as rfa
            res["studio_has_hook"] = hasattr(rfa, "install_rdna_arch_hook")
            res["studio_finders"] = [type(f).__name__ for f in sys.meta_path][:4]
            res["studio_env_switch"] = os.environ.get("FLASH_ATTENTION_TRITON_AMD_ENABLE")
            res["studio_module"] = rfa.__file__
        else:
            os.environ["FLASH_ATTENTION_TRITON_AMD_ENABLE"] = "TRUE"
            if arm == "rdna_forced":
                sys.meta_path.insert(0, _ForceFinder())
            elif arm == "cfg32":
                os.environ["FLASH_ATTENTION_FWD_TRITON_AMD_CONFIG_JSON"] = json.dumps(
                    {"BLOCK_M": 32, "BLOCK_N": 32, "PRE_LOAD_V": False, "num_stages": 1, "num_warps": 4})
            elif arm != "stock":
                raise SystemExit(f"unknown arm {arm}")
        import torch
        import flash_attn
        from flash_attn import flash_attn_func
        u = sys.modules.get(UTILS)
        fp = sys.modules.get("flash_attn.flash_attn_triton_amd.fwd_prefill")
        props = torch.cuda.get_device_properties(0)
        res["device_arch"] = (getattr(props, "gcnArchName", "") or "").split(":")[0]
        res["flash_attn_file"] = flash_attn.__file__
        res["flash_attn_version"] = getattr(flash_attn, "__version__", None)
        if u is None or fp is None:
            raise RuntimeError("flash_attn did not load the Triton AMD backend")
        arch = u.get_arch()
        res["backend_arch"] = {"name": arch.name, "family": arch.family}
        res["rdna_archs"] = sorted(u.RDNA_ARCHS)
        res["fwd_config"] = str(fp.fwd_prefill_autotune_configs[0])
        flush()

        H, D = args.heads, args.head_dim
        for S in [int(s) for s in args.tokens.split(",") if s]:
            gen = torch.Generator().manual_seed(1234 + S)
            q, k, v = (torch.randn((1, S, H, D), generator = gen, dtype = torch.float32).to("cuda", torch.bfloat16)
                       for _ in range(3))
            cell = {"kind": "fwd", "tokens": S, "heads": H, "head_dim": D}
            for _ in range(3):
                out = flash_attn_func(q, k, v)
            torch.cuda.synchronize()
            times = []
            for _ in range(args.iters):
                a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                a.record()
                out = flash_attn_func(q, k, v)
                b.record()
                torch.cuda.synchronize()
                times.append(a.elapsed_time(b))
            cell["times_ms"] = times
            cell["median_ms"] = statistics.median(times)
            cell["out_sha256"] = hashlib.sha256(out.contiguous().view(torch.int16).cpu().numpy().tobytes()).hexdigest()
            cell["finite"] = bool(torch.isfinite(out).all().item())
            if args.accuracy:
                # fp32 math reference, one head at a time (bounded memory), and torch SDPA bf16 for context.
                errs, means = [], []
                for h in range(H):
                    qh, kh, vh = (t[0, :, h].float() for t in (q, k, v))
                    p = torch.softmax((qh @ kh.T) * D ** -0.5, dim = -1)
                    ref = p @ vh
                    d = (out[0, :, h].float() - ref).abs()
                    errs.append(d.max().item())
                    means.append(d.mean().item())
                    del p, ref, d
                cell["max_abs_vs_fp32"] = max(errs)
                cell["mean_abs_vs_fp32"] = sum(means) / len(means)
                sd = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2)
                cell["max_abs_vs_sdpa_bf16"] = (out.float() - sd.float()).abs().max().item()
                serrs = []
                for h in range(H):
                    qh, kh, vh = (t[0, :, h].float() for t in (q, k, v))
                    ref = torch.softmax((qh @ kh.T) * D ** -0.5, dim = -1) @ vh
                    serrs.append((sd[0, :, h].float() - ref).abs().max().item())
                cell["sdpa_bf16_max_abs_vs_fp32"] = max(serrs)
                del sd
            res["cells"].append(cell)
            flush()
            del q, k, v, out
            torch.cuda.empty_cache()

        for S in [int(s) for s in args.bwd_tokens.split(",") if s]:
            gen = torch.Generator().manual_seed(4321 + S)
            q, k, v = (torch.randn((1, S, H, D), generator = gen, dtype = torch.float32).to("cuda", torch.bfloat16)
                       .requires_grad_(True) for _ in range(3))
            go = torch.randn((1, S, H, D), generator = gen, dtype = torch.float32).to("cuda", torch.bfloat16)
            cell = {"kind": "fwd_bwd", "tokens": S, "heads": H, "head_dim": D}

            def step():
                q.grad = k.grad = v.grad = None
                o = flash_attn_func(q, k, v)
                o.backward(go)
                return o

            for _ in range(3):
                step()
            torch.cuda.synchronize()
            times = []
            for _ in range(args.iters):
                a, b = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                a.record()
                step()
                b.record()
                torch.cuda.synchronize()
                times.append(a.elapsed_time(b))
            cell["times_ms"] = times
            cell["median_ms"] = statistics.median(times)
            cell["finite"] = bool(all(torch.isfinite(t.grad).all().item() for t in (q, k, v)))
            if args.accuracy:
                qf, kf, vf = (t.detach().float().requires_grad_(True) for t in (q, k, v))
                of = torch.nn.functional.scaled_dot_product_attention(
                    qf.transpose(1, 2), kf.transpose(1, 2), vf.transpose(1, 2)).transpose(1, 2)
                of.backward(go.float())
                cell["grad_max_abs_vs_fp32"] = {n: (t.grad.float() - r.grad).abs().max().item()
                                                for n, t, r in (("q", q, qf), ("k", k, kf), ("v", v, vf))}
                del qf, kf, vf, of
            res["cells"].append(cell)
            flush()
            del q, k, v, go
            torch.cuda.empty_cache()
        res["ok"] = True
    except BaseException as e:  # noqa: BLE001
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()[-3000:]
    flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
