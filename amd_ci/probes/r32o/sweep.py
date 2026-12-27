"""Time each Winograd kernel alone in several settings, for the layers of a 1280x704 decode. python sweep.py TREE OUT.json [--quick] [--limit-min M]"""
import argparse, json, os, sys, time
p = argparse.ArgumentParser(); p.add_argument("tree"); p.add_argument("out"); p.add_argument("--quick", action = "store_true"); p.add_argument("--dry", action = "store_true"); p.add_argument("--limit-min", type = float, default = 14); a = p.parse_args(); T0 = time.time()
sys.path.insert(0, os.path.join(a.tree, "studio", "backend"))
import torch
from core.inference import diffusion_rocm_triton_conv3d as R
mod = R._kernels(); assert mod is not None
from core.inference.rocm_triton_conv3d import _config, _launch as L, _prepack as P, _utils as U, conv3d_winograd_hw_f4x3 as W
def big(bt, bc, w, k): return {"BLOCK_T": bt, k: bc, "num_stages": 1, "num_warps": w}
TR = [(1, 256, 4), (8, 32, 8), (8, 32, 4), (4, 64, 8), (8, 64, 8), (16, 32, 8), (16, 16, 8), (16, 16, 4), (32, 8, 8)]
GE = [(64, 64, 64, 2, 8), (64, 64, 64, 4, 8), (128, 64, 64, 8, 8), (128, 128, 64, 8, 8), (128, 64, 64, 8, 4), (128, 128, 64, 8, 2), (64, 128, 64, 4, 8), (256, 64, 64, 8, 4), (128, 64, 64, 4, 8)]
LAYERS = [(256, 256, 6, 352, 640), (512, 512, 6, 176, 320), (512, 256, 6, 352, 640), (1024, 1024, 4, 88, 160), (1024, 512, 6, 176, 320)]
dev = "cuda"; res = []; sync = torch.cuda.synchronize
BF = torch.half if a.dry else torch.bfloat16
if a.quick: LAYERS = LAYERS[:1]
if a.dry: LAYERS, dev, sync, TR, GE = [(64, 64, 4, 16, 24)], "cpu", (lambda: None), TR[1:3], GE[2:4]; torch.cuda.empty_cache = lambda: None
def timed(f):
    f(); sync(); t = []
    for _ in range(1 if a.dry else 5): s = time.perf_counter(); f(); sync(); t.append((time.perf_counter() - s) * 1e3)
    return round(min(t), 2), round(sorted(t)[len(t) // 2], 2)
def note(**k): res.append(k); print("SWEEP", json.dumps(k), flush = True); json.dump(res, open(a.out, "w"))
for C, K, D, H, Wd in LAYERS:
    if (time.time() - T0) / 60 > a.limit_min: print("limit"); break
    OD, th, tw = D - 2, H // 4, Wd // 4; lay = f"{C}->{K} D{D} {H}x{Wd}"; x = torch.randn(1, C, D, H, Wd, device = dev, dtype = BF); w = torch.randn(K, C, 3, 3, 3, device = dev, dtype = BF) * 0.05; b = torch.randn(K, device = dev); y = torch.empty(1, K, OD, H, Wd, device = dev, dtype = BF)
    u, cp = P.prepack_winograd_hw_filter_f4x3(w)
    for mib in (64, 32, 16, 128, 256, 1024) if not a.quick else (64,):
        U.WINOGRAD_STRIP_BYTES = mib << 20
        for md in (torch.float32, torch.float16):
            if mib != 64 and md != torch.float32: continue
            rows = U.winograd_strip_rows(cp, D, OD, K, th, tw); Th = rows * tw; Tv, To = D * Th, OD * Th; strips = [min(r, th - rows) for r in range(0, th, rows)]; V = torch.empty(36 * Tv * cp + 256 * cp, device = dev, dtype = torch.float16); M = torch.empty((36, To, K), device = dev, dtype = md)
            def inp(c):
                for r in strips: W._winograd_hw_f4x3_input_transform_kernel[L._make_wino_input_grid(rows, tw, cp, D)](x, V, C, cp, D, H, Wd, Th, tw, Tv, r, 1, 1, Cb = 64, CBLOCKED = False, **c)
            def mul(c):
                for r in strips: W._winograd_hw_f4x3_batched_gemm_kernel[L._make_wino_gemm_grid(To, K)](V, u, M, Th, Tv, To, K, cp, **c)
            def outp(c):
                for r in strips: W._winograd_hw_f4x3_output_transform_kernel[L._make_wino_output_grid(rows, tw, K, OD)](M, b, y, K, OD, H, Wd, Th, tw, To, r, HAS_BIAS = True, ACTIVATION = "none", **c)
            full = mib == 64 and md == torch.float32
            for stage, f, cs in (("input", inp, [big(*t, "BLOCK_C") for t in (TR if full else TR[1:2])]), ("gemm", mul, [dict(BLOCK_M = m, BLOCK_N = n, BLOCK_K = k, num_warps = q, GROUP_SIZE_M = g, num_stages = 1) for m, n, k, q, g in (GE if full else GE[2:4])]), ("output", outp, [big(*t, "BLOCK_K") for t in (TR if full else TR[1:2])])):
                for c in cs:
                    if stage == "input" and md != torch.float32: continue
                    try: lo, med = timed(lambda: f(c)); note(layer = lay, stage = stage, mib = mib, m = str(md)[6:], cfg = c, strips = len(strips), min_ms = lo, med_ms = med)
                    except Exception as e: note(layer = lay, stage = stage, mib = mib, cfg = c, error = repr(e)[:300])
    U.WINOGRAD_STRIP_BYTES = 64 << 20; ref = None
    for name, on in (("direct", False), ("winograd", True)):
        mod.ALLOW_WINOGRAD = on; f = lambda: mod.conv3d(x, w, b, (1, 1, 1), (0, 1, 1), (1, 1, 1)); lo, med = timed(f); z = f().float(); ref = z if ref is None else ref; note(layer = lay, stage = "whole " + name, min_ms = lo, med_ms = med, rel_to_direct = float((z - ref).norm() / ref.norm()))
    del x, y, u, V, M, z, ref; torch.cuda.empty_cache()
print("sweep done", round((time.time() - T0) / 60, 1), "min", flush = True)
