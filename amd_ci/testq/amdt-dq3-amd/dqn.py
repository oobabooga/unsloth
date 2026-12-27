"""The card's unpacker tile (_dequant_tile) against 16 rows x 256 values over widths and sizes: whole weights and experts. dqn.py OUT.json"""
import json, os, statistics as st, sys, time
import torch
from unsloth_zoo.gguf_kernels import ops as o
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, GGML_BLOCK
from unsloth_zoo.gguf_kernels.testing import random_packed
C = torch.cuda; res = []; arch = C.get_device_properties(0).gcnArchName.split(":")[0]; CARD = o._ROCM_DEQUANT_TILES[arch]; LOW = int(os.environ.get("LOW", 0)); T0 = time.time(); LIMIT = float(os.environ.get("LIMIT_S", 500)); print("DN", C.get_device_name(), arch, CARD, flush = True); m0 = 1 << 20
def turns(f):
    k = max(4, min(60, int(3e-3 / max(1e-6, t1(f, 1, 3) / 1e3)))); R = {0: [], 1: []}
    for r in range(5):
        for v in (0, 1, 1, 0): R[v].append(t1(f, v, k))
    return st.median(R[0]), st.median(R[1])
def t1(f, v, k):
    f(v); C.synchronize(); s = time.perf_counter()
    for _ in range(k): f(v)
    C.synchronize(); return (time.perf_counter() - s) / k * 1e3
for n in os.environ.get("TYPES", "Q4_K,Q6_K,Q8_0,MXFP4,Q2_0,Q3_K,IQ2_XXS,Q4_1").split(","):
    t = getattr(T, n); qk = GGML_BLOCK[t][0]; least = CARD[0 if qk == 256 else 1]
    for K in (256, 512, 640, 768, 1024, 1280, 1536, 2048, 2560, 2816, 3584, 5120):
        if K % qk: continue
        for M in ((1, 2, 4, 8, 16, 32, 64) if K in (512, 1024, 2560) else (2, 8, 32)):
            if M * m0 < max(LOW, 0) or time.time() - T0 > LIMIT: continue
            N = M * m0 // K; E = 8; N -= N % E; p = random_packed(t, N, K, seed = 1, special = False, device = "cuda").reshape(N, -1).contiguous(); cnt = torch.arange(E, device = "cuda", dtype = torch.int32) % 2; buf = torch.zeros(E, N // E, K, dtype = torch.bfloat16, device = "cuda")
            def card(v): o._ROCM_DEQUANT_CARDS[0] = (0, 0, CARD[2]) if v else None
            def whole(v): card(v); return o._dequant_triton(p, t, (N, K), torch.bfloat16)
            def exps(v): card(v); return o._dequant_window(p.view(E, N // E, -1), t, (E, N // E, K), torch.bfloat16, cnt, 0, out = buf)
            same = torch.equal(whole(0), whole(1)); a = turns(whole); b = turns(exps); on = N * K >= least; tile = o._dequant_tile(qk, K, N * K, 0) if card(1) is None else None
            res.append(dict(type = n, K = K, M = M, on = on, same = same, whole = a, experts = b)); print("DN", n, "K", K, M, "M values", "ON " if on else "off", tile, "whole", round(a[0], 4), round(a[1] / a[0], 2), "experts", round(b[0], 4), round(b[1] / b[0], 2), "" if same else "DIFFERENT", "SLOWER" if on and max(a[1] / a[0], b[1] / b[0]) > 1.02 else "", flush = True); json.dump(res, open(sys.argv[1], "w")); del p, buf
print("DNDONE", flush = True)
