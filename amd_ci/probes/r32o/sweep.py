"""Whole layers of the decoder with the direct kernel and with Winograd in several settings. python sweep.py TREE OUT.json"""
import json, os, sys, time
T0 = time.time(); tree, out = sys.argv[1:3]; sys.path.insert(0, os.path.join(tree, "studio", "backend"))
import torch
from core.inference import diffusion_rocm_triton_conv3d as R
mod = R._kernels(); assert mod is not None
from core.inference.rocm_triton_conv3d import _config, _utils as U
TB = _config.TABLES["gfx1151"]; NAME = "CONV3D-WINO-HW-F4X3-"; START = {k: dict(TB[NAME + k]["any"]) for k in ("INPUT", "GEMM", "OUTPUT")}
g = lambda m, n, k, w, gr = 8: {"GEMM": dict(BLOCK_M = m, BLOCK_N = n, BLOCK_K = k, GROUP_SIZE_M = gr, num_stages = 1, num_warps = w)}
t = lambda bt, bc, w: {"INPUT": dict(BLOCK_T = bt, BLOCK_C = bc, num_stages = 1, num_warps = w), "OUTPUT": dict(BLOCK_T = bt, BLOCK_K = bc, num_stages = 1, num_warps = w)}
GE = {"64x64w4": g(64, 64, 64, 4), "64x64w2": g(64, 64, 64, 2), "128x64w8": g(128, 64, 64, 8), "128x128w8": g(128, 128, 64, 8), "64x64w4k32": g(64, 64, 32, 4), "64x64w4g2": g(64, 64, 64, 4, 2), "128x64w8k128": g(128, 64, 128, 8)}
TR = {"t8x32": t(8, 32, 8), "t16x16": t(16, 16, 8), "t16x16w4": t(16, 16, 4), "t16x64": t(16, 64, 8)}
LAYERS = [(256, 256, 6, 352, 640), (512, 512, 6, 176, 320), (512, 256, 6, 352, 640), (1024, 1024, 4, 88, 160), (1024, 512, 6, 176, 320), (256, 256, 6, 240, 416), (512, 512, 6, 120, 208), (1024, 1024, 4, 60, 104)]
res = []; sync = torch.cuda.synchronize
def one(f): sync(); s = time.perf_counter(); f(); sync(); return (time.perf_counter() - s) * 1e3
for C, K, D, H, W in LAYERS:
    x = torch.randn(1, C, D, H, W, device = "cuda", dtype = torch.bfloat16); w = torch.randn(K, C, 3, 3, 3, device = "cuda", dtype = torch.bfloat16) * 0.05; b = torch.randn(K, device = "cuda", dtype = torch.bfloat16); f = lambda: mod.conv3d(x, w, b, (1, 1, 1), (0, 1, 1), (1, 1, 1))
    small = H in (240, 120, 60); arms = {"direct": (None, 64)}
    for mib in (64,) if small else (64, 80, 128): arms[f"64x64w4 {mib}"] = ({}, mib)
    if small: arms["64x64w4 32"] = ({}, 32)
    else:
        for n, c in list(GE.items())[1:]: arms[f"{n} 64"] = (c, 64)
        for n, c in TR.items(): arms[f"{n} 64"] = (c, 64)
    ms = {a: [] for a in arms}; rel = {}; first = None
    for r in range(4):
        for a, (c, mib) in arms.items():
            mod.ALLOW_WINOGRAD = c is not None; U.WINOGRAD_STRIP_BYTES = mib << 20
            for k, v in START.items(): TB[NAME + k]["any"] = (c or {}).get(k, v)
            _config._get_conv_config_cached.cache_clear()
            if c: assert all(_config.get_conv_config(NAME + k) == v for k, v in c.items())
            try:
                if r == 0:
                    y = f().float(); first = y if first is None else first; rel[a] = round(float((y - first).norm() / first.norm()), 6); y = None
                else: one(f); ms[a] += [one(f), one(f)]
            except Exception as e: rel[a] = repr(e)[:200]
    rows = U.winograd_strip_rows
    for a, (c, mib) in arms.items():
        U.WINOGRAD_STRIP_BYTES = mib << 20; q = sorted(ms[a]) or [-1]; n = rows(C, D, D - 2, K, H // 4, W // 4); e = dict(layer = f"{C}->{K} D{D} {H}x{W}", arm = a, rows = n, min_ms = round(q[0], 2), med_ms = round(q[len(q) // 2], 2), max_ms = round(q[-1], 2), rel = rel.get(a)); res.append(e); print("SWEEP", json.dumps(e), flush = True)
    json.dump(res, open(out, "w")); del x, w, first; torch.cuda.empty_cache()
print("sweep done", round((time.time() - T0) / 60, 1), "min", flush = True)
