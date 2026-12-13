#!/usr/bin/env python3
"""Probe: raw Triton launches on a REAL ROCm tensor, eager vs torch.jit.trace.

Kernels: the ROCm heads-major copy (diffusion_attention._heads_major) and the MiniMax-H3 row modulate
(video_minimax_h3_rowmod.modulate). Records the real launch count in eager (engagement) and while tracing, and
whether the traced function replayed on a NEW input gives the stock result. Writes JSON to --out only.
Pairs with criteria/raw_launch_trace.py.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path


def _err(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[:300]}"


def _hm(torch, A) -> dict:
    o: dict = {}
    orig = A._heads_major_kernel
    count = [0]

    def counted():
        k = orig()

        class W:
            def __getitem__(self, grid):
                f = k[grid]

                def run(*a, **kw):
                    count[0] += 1
                    return f(*a, **kw)

                return run

        return W()

    A._heads_major_kernel = counted

    def bshd(seed):
        g = torch.Generator(device = "cuda").manual_seed(seed)
        full = torch.randn(2, 70, 3 * 2 * 64, generator = g, device = "cuda").to(torch.bfloat16)
        return full[..., : 2 * 64].unflatten(-1, (2, 64))

    def stock(t):
        return t.permute(0, 2, 1, 3).contiguous().permute(0, 2, 1, 3)

    t = bshd(1)
    got = A._heads_major(t)
    torch.cuda.synchronize()
    o["eager_launches"] = count[0]
    o["eager_equal"] = bool(torch.equal(got, stock(t)))
    count[0] = 0
    t1, t2 = bshd(2), bshd(3)
    try:
        traced = torch.jit.trace(lambda x: A._heads_major(x) * 1, (t1,), check_trace = False)
        o["trace_error"] = None
        o["trace_launches"] = count[0]
        count[0] = 0
        r = traced(t2)
        torch.cuda.synchronize()
        o["replay_launches"] = count[0]
        o["replay_equal"] = bool(torch.equal(r, stock(t2)))
        o["graph_has_permute_contiguous"] = "contiguous" in str(traced.graph)
    except Exception as e:  # noqa: BLE001
        o["trace_error"] = _err(e)
        o["trace_launches"] = count[0]
    o["hm_failed_flag"] = bool(A._HM_FAILED[0])
    return o


def _rowmod(torch, R) -> dict:
    o: dict = {}
    count = [0]
    orig = R._launch_modulate

    def counted(*a, **kw):
        count[0] += 1
        return orig(*a, **kw)

    R._launch_modulate = counted
    x, (s0, s1, *_r), idx, _out = R._probe("cuda", torch.bfloat16, 64, 5, rows = 9)
    o["shapes"] = [list(x.shape), list(s1.shape), list(idx.shape)]
    with torch.no_grad():
        try:
            o["verdict"] = R.verdict(x)
        except Exception as e:  # noqa: BLE001
            o["verdict_error"] = _err(e)
        y = R.modulate(x, s1, s0, idx)
        torch.cuda.synchronize()
        o["eager_launches"] = count[0]
        o["eager_equal"] = bool(torch.equal(y, R.reference_modulate(x, s1, s0, idx)))
        count[0] = 0
        x2 = torch.randn_like(x)
        try:
            traced = torch.jit.trace(lambda a: R.modulate(a, s1, s0, idx), (x,), check_trace = False)
            o["trace_error"] = None
            o["trace_launches"] = count[0]
            r = traced(x2)
            torch.cuda.synchronize()
            o["replay_equal"] = bool(torch.equal(r, R.reference_modulate(x2, s1, s0, idx)))
        except Exception as e:  # noqa: BLE001
            o["trace_error"] = _err(e)
            o["trace_launches"] = count[0]
    return o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.checkout / "studio" / "backend"))
    obs: dict = {"state": args.state}
    try:
        import torch

        obs["hip"] = getattr(torch.version, "hip", None)
        obs["torch"] = torch.__version__
        obs["arch"] = getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)
        try:
            import triton

            obs["triton"] = triton.__version__
        except Exception as e:  # noqa: BLE001
            obs["triton"] = None
            obs["triton_error"] = _err(e)
    except Exception as e:  # noqa: BLE001
        obs["torch_error"] = _err(e)
    for key, mod in (("heads_major", "diffusion_attention"), ("rowmod", "video_minimax_h3_rowmod")):
        try:
            import importlib

            m = importlib.import_module(f"core.inference.{mod}")
            obs[key] = _hm(torch, m) if key == "heads_major" else _rowmod(torch, m)
        except Exception as e:  # noqa: BLE001
            obs[key] = {"error": _err(e), "tb": traceback.format_exc()[-1500:]}
    args.out.write_text(json.dumps(obs, indent = 2, default = str), encoding = "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
