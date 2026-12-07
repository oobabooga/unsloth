#!/usr/bin/env python3
"""Per state: which path fast_linear_forward takes for 2..512 decode rows on Qwen3-4B / 8B projection shapes
(NF4, blocksize 64, double quant), its time beside dequantize + GEMM and bitsandbytes' matmul_4bit timed
directly in the same process, the error of each against an fp32 dequantized reference, and bitsandbytes'
own fused-or-dequantize choice. Observes only; criteria/bnb_rows_perf.py judges.

  python bnb_rows_perf_probe.py --state base --checkout states/base --out obs.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import traceback

SHAPES = {
    "4B": [(4096, 2560), (1024, 2560), (1024, 2560), (2560, 4096), (9728, 2560), (9728, 2560), (2560, 9728)],
    "8B": [(4096, 4096), (1024, 4096), (1024, 4096), (4096, 4096), (12288, 4096), (12288, 4096), (4096, 12288)],
}
ROWS = [2, 8, 16, 17, 32, 64, 128, 256, 384, 512, 640]
ROUNDS = 3
ITERS = 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    obs: dict = {"state": a.state, "checkout": os.path.abspath(a.checkout)}
    try:
        run(obs)
    except Exception as e:  # noqa: BLE001
        obs["error"] = f"{type(e).__name__}: {e}"
        obs["traceback"] = traceback.format_exc()
    with open(a.out, "w", encoding = "utf-8") as fh:
        json.dump(obs, fh, indent = 1)
    return 0


def run(obs: dict) -> None:
    sys.path.insert(0, os.path.abspath(obs["checkout"]))
    import unsloth  # noqa: F401
    import torch
    import bitsandbytes as bnb
    from bitsandbytes.backends.cuda import ops as bops
    import unsloth.kernels.utils as U

    dev = torch.device("cuda", 0)
    obs.update(torch = torch.__version__, hip = torch.version.hip, bnb = bnb.__version__,
               arch = torch.cuda.get_device_properties(dev).gcnArchName, unsloth_file = unsloth.__file__,
               gpu_available = torch.cuda.is_available())
    obs["bnb_custom_max_m"] = getattr(bops, "_gemm_4bit_custom_max_m", None)

    calls = {"n": 0}
    real = bnb.matmul_4bit

    def counted(*args, **kw):
        calls["n"] += 1
        return real(*args, **kw)

    cells = []
    g = torch.Generator(device = "cpu").manual_seed(0)
    for model, shapes in SHAPES.items():
        for dtype in (torch.bfloat16, torch.float16):
            layers = []
            for N, K in shapes:
                lin = bnb.nn.Linear4bit(K, N, bias = False, compute_dtype = dtype, quant_type = "nf4",
                                        compress_statistics = True)
                lin.weight = bnb.nn.Params4bit((torch.randn(N, K, generator = g) * 0.02).to(dtype),
                                               requires_grad = False, quant_type = "nf4",
                                               compress_statistics = True, blocksize = 64)
                lin = lin.to(dev).eval()
                W = lin.weight
                ref_w = bnb.functional.dequantize_4bit(W.data, W.quant_state).float()
                layers.append((lin, W, W.quant_state, ref_w))
            for rows in ROWS:
                cells.append(cell(torch, bnb, bops, U, layers, model, dtype, rows, g, calls, counted, real))
            del layers
            torch.cuda.empty_cache()
    obs["cells"] = cells


def cell(torch, bnb, bops, U, layers, model, dtype, rows, g, calls, counted, real):
    dev = torch.device("cuda", 0)
    xs = [torch.randn(rows, 1, int(qs.shape[1]), generator = g).to(dev, dtype)
          for (_, W, qs, _) in layers]

    def selected():
        for (lin, _, _, _), x in zip(layers, xs):
            U.fast_linear_forward(lin, x)

    def dequant():
        for (_, W, qs, _), x in zip(layers, xs):
            w = U.fast_dequantize(W.t(), qs, use_global_buffer = True, dtype = dtype)
            torch.matmul(x, w)

    def fused():
        for (_, W, qs, _), x in zip(layers, xs):
            real(x, W.t(), quant_state = qs)

    picks = []
    for (_, W, qs, _), x in zip(layers, xs):
        N, K = int(qs.shape[0]), int(qs.shape[1])
        try:
            p = bool(bops._gemm_4bit_use_custom_fn(0, dtype, rows, N, K))
            mm = getattr(bops, "_gemm_4bit_custom_max_m", None)
            picks.append(p and (mm is None or rows <= mm))
        except Exception:  # noqa: BLE001
            picks.append(None)

    with torch.no_grad():
        bnb.matmul_4bit = counted
        try:
            calls["n"] = 0
            outs = [U.fast_linear_forward(lin, x) for (lin, _, _, _), x in zip(layers, xs)]
            torch.cuda.synchronize()
            fused_calls = calls["n"]
        finally:
            bnb.matmul_4bit = real
        errs = {"selected": [], "dequant": [], "fused": []}
        for (lin, W, qs, ref_w), x, o in zip(layers, xs, outs):
            ref = x.float().reshape(rows, -1) @ ref_w.t()
            den = float(ref.abs().max())
            d = U.fast_dequantize(W.t(), qs, use_global_buffer = False, dtype = dtype)
            for name, y in (("selected", o), ("dequant", torch.matmul(x, d)), ("fused", real(x, W.t(), quant_state = qs))):
                errs[name].append(float((y.float().reshape(rows, -1) - ref).abs().max()) / (den or 1.0))
        times = {"selected": [], "dequant": [], "fused": []}
        order = ["selected", "dequant", "fused"]
        fns = {"selected": selected, "dequant": dequant, "fused": fused}
        for f in fns.values():
            for _ in range(3):
                f()
        torch.cuda.synchronize()
        for r in range(ROUNDS):
            for name in order[r % 3:] + order[: r % 3]:
                s, e = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
                s.record()
                for _ in range(ITERS):
                    fns[name]()
                e.record()
                torch.cuda.synchronize()
                times[name].append(s.elapsed_time(e) / ITERS)
    med = {k: statistics.median(v) for k, v in times.items()}
    spread = {k: (max(v) - min(v)) / statistics.median(v) for k, v in times.items()}
    return {"model": model, "dtype": str(dtype).replace("torch.", ""), "rows": rows,
            "fused_calls": fused_calls, "n_proj": len(layers), "bnb_picks": picks,
            "ms": med, "spread": spread, "err": {k: max(v) for k, v in errs.items()}}


if __name__ == "__main__":
    sys.exit(main())
