#!/usr/bin/env python3
"""RDNA W8A8 GEMM microbenchmark: main's lane indexing (ZERO_TAIL=False, the exact main source) vs redirected
discarded lanes (ZERO_TAIL=True) in ONE process on the head tree's w8a8_mm, every tile (today's default + every
RACE_TILES entry), Qwen-Image-2.1 1024^2 and FLUX.3 Klein GEMM shapes. A third arm "base2" relaunches the main
binary interleaved with the other two: the A/A noise. torch.equal of every head output against main, plus a
correctness-only set of ragged shapes (partial M / N / K, bias, fp16 / bf16).

  micro.py --checkout TREE --out micro.json [--rounds 7] [--iters 10]"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--checkout", required = True)
ap.add_argument("--out", required = True)
ap.add_argument("--rounds", type = int, default = 7)
ap.add_argument("--iters", type = int, default = 10)
a = ap.parse_args()
sys.path.insert(0, str(Path(a.checkout).resolve() / "studio" / "backend"))
out = Path(a.out)
rec: dict = {"timing": [], "exact": [], "ok": False}


def save():
    out.write_text(json.dumps(rec, indent = 1, default = str), encoding = "utf-8")


# (family, M, N, K): Qwen-Image-2.1 1024^2 (4096 image + 64 text rows; 4301 a longer prompt), FLUX.3 Klein 1024^2
SHAPES = [
    ("qwen21", 4160, 4096, 4096),
    ("qwen21", 4160, 12288, 4096),
    ("qwen21", 4160, 24576, 4096),
    ("qwen21", 4160, 4096, 12288),
    ("qwen21", 4301, 4096, 4096),
    ("qwen21", 4301, 4096, 12288),
    ("klein", 4096, 3072, 3072),
    ("klein", 4096, 18432, 3072),
    ("klein", 4096, 3072, 9216),
    ("klein", 8192, 3072, 3072),
    ("small", 512, 4096, 4096),
]
EXACT = [(m, n, k) for m in (1, 64, 1023, 1040, 4301) for n, k in ((48, 320), (4096, 4096))] + [
    (4160, 12288, 4096), (4160, 4096, 12288), (1040, 200, 384)]

try:
    import torch

    import core.inference.diffusion_native_w8a8_rdna as r
    import core.inference.diffusion_rdna_int8_tile_race as race

    rec["torch"] = torch.__version__
    rec["hip"] = getattr(torch.version, "hip", None)
    import triton
    rec["triton"] = triton.__version__
    dev = torch.device("cuda", 0)
    rec["gpu"] = torch.cuda.get_device_name(0)
    arch = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")).split(":")[0]
    rec["arch"] = arch
    rec["rdna_file"] = r.__file__
    import inspect
    src = inspect.getsource(r)
    rec["has_zero_tail"] = "ZERO_TAIL" in src
    kern = r._kernels()

    def launch(cfg, zt, xq, xs, wq, ws, bias, o, m, n, k):
        bm, bn, bk, gm, warps, stages = cfg
        kern.w8a8_mm[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
            xq, wq, xs, ws, bias if bias is not None else ws, o, m, n, k,
            HAS_BIAS = bias is not None, EVEN_K = k % bk == 0, ZERO_TAIL = zt, BLOCK_M = bm, BLOCK_N = bn,
            BLOCK_K = bk, GROUP_M = gm, num_warps = warps, num_stages = stages, enable_fp_fusion = False)

    def operands(m, n, k, dtype, with_bias, seed):
        g = torch.Generator(device = "cpu").manual_seed(seed)
        xq = torch.randint(-127, 128, (m, k), dtype = torch.int8, generator = g).to(dev)
        xs = (torch.rand(m, 1, generator = g) * 1e-2 + 1e-4).to(dev)
        wq = torch.randint(-127, 128, (n, k), dtype = torch.int8, generator = g).to(dev)
        ws = (torch.rand(n, generator = g) * 1e-2 + 1e-4).to(dev)
        bias = torch.randn(n, generator = g).to(dev, dtype) if with_bias else None
        return xq, xs, wq, ws, bias

    tiles_all = list(dict.fromkeys(list(race.RACE_TILES)))
    # correctness: every tile, both dtypes, both bias states, head vs main bit for bit and vs reference_mm
    for m, n, k in EXACT:
        for dtype in (torch.bfloat16, torch.float16):
            for with_bias in (False, True):
                xq, xs, wq, ws, bias = operands(m, n, k, dtype, with_bias, m * 7 + n + k)
                ref = r.reference_mm(xq, xs, wq, ws, bias, dtype)
                for cfg in [r._mm_cfg(m, k, arch)] + tiles_all + [r._CFG["mm_small"], r._CFG["mm_large"],
                                                                 r._CFG["mm_large_short_k"]]:
                    o0 = torch.full((m, n), float("nan"), device = dev, dtype = dtype)
                    o1 = torch.full((m, n), float("nan"), device = dev, dtype = dtype)
                    launch(cfg, False, xq, xs, wq, ws, bias, o0, m, n, k)
                    launch(cfg, True, xq, xs, wq, ws, bias, o1, m, n, k)
                    # guard rows/cols: an out-of-bounds store would land past the [m, n] view of a padded buffer
                    pad = torch.full((m + 3, n), float("nan"), device = dev, dtype = dtype)
                    launch(cfg, True, xq, xs, wq, ws, bias, pad, m, n, k)
                    torch.cuda.synchronize()
                    rec["exact"].append({"m": m, "n": n, "k": k, "dtype": str(dtype), "bias": with_bias,
                                         "cfg": list(cfg), "equal_main": bool(torch.equal(o0, o1)),
                                         "main_eq_ref": bool(torch.equal(o0, ref)),
                                         "guard_clean": bool(torch.isnan(pad[m:]).all()),
                                         "pad_equal": bool(torch.equal(pad[:m], o1))})
    save()
    rec["exact_all_equal"] = all(e["equal_main"] and e["guard_clean"] and e["pad_equal"] for e in rec["exact"])
    # timing
    ev = lambda: torch.cuda.Event(enable_timing = True)  # noqa: E731
    for fam, m, n, k in SHAPES:
        today = r._mm_cfg(m, k, arch)
        tiles = [("today", today)] + [(f"race{i}", t) for i, t in enumerate(race.RACE_TILES) if t != today]
        xq, xs, wq, ws, bias = operands(m, n, k, torch.bfloat16, False, 99)
        for tname, cfg in tiles:
            outs = {arm: torch.empty(m, n, device = dev, dtype = torch.bfloat16) for arm in ("base", "head", "base2")}
            zt = {"base": False, "head": True, "base2": False}
            for arm in outs:
                for _ in range(3):
                    launch(cfg, zt[arm], xq, xs, wq, ws, None, outs[arm], m, n, k)
            torch.cuda.synchronize()
            ms = {arm: [] for arm in outs}
            arms = list(outs)
            for rd in range(a.rounds):
                for arm in arms[rd % 3:] + arms[:rd % 3]:
                    s, e = ev(), ev()
                    s.record()
                    for _ in range(a.iters):
                        launch(cfg, zt[arm], xq, xs, wq, ws, None, outs[arm], m, n, k)
                    e.record()
                    e.synchronize()
                    ms[arm].append(s.elapsed_time(e) / a.iters)
            med = {arm: statistics.median(v) for arm, v in ms.items()}
            rec["timing"].append({"family": fam, "m": m, "n": n, "k": k, "tile": tname, "cfg": list(cfg),
                                  "ms": med, "all": ms, "head_over_base": med["head"] / med["base"],
                                  "aa": med["base2"] / med["base"],
                                  "equal": bool(torch.equal(outs["base"], outs["head"]))})
            save()
            print(fam, m, n, k, tname, {kk: round(v, 4) for kk, v in med.items()}, flush = True)
    rec["ok"] = True
except BaseException as e:  # noqa: BLE001
    rec["error"] = f"{type(e).__name__}: {e}"
    rec["traceback"] = traceback.format_exc()[-6000:]
save()
