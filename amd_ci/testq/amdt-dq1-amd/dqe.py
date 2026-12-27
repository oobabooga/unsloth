"""Experts unpacked a window at a time (_dequant_window, half of them without tokens): today's tile against the card's new one"""
import json, os, statistics as st, sys, time
import torch
from unsloth_zoo.gguf_kernels import ops as o
from unsloth_zoo.gguf_kernels.formats import GGMLType as T
from unsloth_zoo.gguf_kernels.testing import random_packed
C = torch.cuda; res = []; arch = C.get_device_properties(0).gcnArchName.split(":")[0]; NEW = o._ROCM_DEQUANT_TILES.get(arch) or (0, 2, 1024)
print("DE", C.get_device_name(), arch, NEW, flush = True)
for n in ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q3_K", "Q2_K", "IQ2_XXS", "MXFP4"):
    t = getattr(T, n)
    for E, N, K in ((64, 1024, 2048), (64, 2048, 512), (16, 768, 2048), (4, 1024, 2048), (2, 512, 1024)):
        p = random_packed(t, E * N, K, seed = 1, special = False, device = "cuda").reshape(E, N, -1).contiguous(); cnt = torch.arange(E, device = "cuda", dtype = torch.int32) % 2; out = torch.zeros(E, N, K, dtype = torch.bfloat16, device = "cuda")
        def go(a): o._ROCM_DEQUANT_CARDS[0] = (0, *NEW[1:]) if a else None; return o._dequant_window(p, t, (E, N, K), torch.bfloat16, cnt, 0, out = out)
        go(0); a = out.clone(); out.zero_(); go(1); same = torch.equal(a, out); R = {0: [], 1: []}; k = max(5, min(60, int(4e8 / (E * N * K))))
        for r in range(6):
            for v in (0, 1, 1, 0):
                C.synchronize(); s = time.perf_counter()
                for _ in range(k): go(v)
                C.synchronize(); R[v].append((time.perf_counter() - s) / k * 1e3)
        m = [st.median(R[v]) for v in (0, 1)]; res.append(dict(type = n, shape = (E, N, K), same = same, ms = m)); print("DE", n, E, N, K, round(E * N * K / 2**20, 2), "M: old", round(m[0], 4), "new", round(m[1], 4), "ratio", round(m[1] / m[0], 2), "" if same else "DIFFERENT", flush = True); json.dump(res, open(sys.argv[1], "w")); del p, out, a
print("DEDONE", flush = True)
