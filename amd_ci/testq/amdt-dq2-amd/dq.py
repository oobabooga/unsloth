"""zoo #4512 on Radeon: a Q4_K matrix unpacked with the old branch of dequantize_kernel and with the new one (each byte read once), in turns"""
import json, statistics as st, sys, time
import torch, triton
from unsloth_zoo.gguf_kernels import ops as o
from unsloth_zoo.gguf_kernels.testing import random_packed
C = torch.cuda; print("DQ", C.get_device_name(), torch.__version__, triton.__version__, "taken today", o._dense_q4_k_card(0), flush = True); res = []
def on(v): o._dense_q4_k = lambda *a: v and a[0] == o.T.Q4_K
for N, K in ((256, 256), (512, 512), (512, 1024), (1024, 1024), (2048, 1024), (1024, 2048), (2048, 2048), (2048, 4096), (4096, 3072), (2048, 6144), (4096, 4096), (6144, 6144), (6144, 24576), (24576, 6144)):
    p = random_packed(12, N, K, seed = 1, special = False, device = "cuda"); f = lambda: o._dequant_triton(p, 12, (N, K), torch.bfloat16)
    on(False); a = f(); on(True); b = f(); same = torch.equal(a, b); del a, b; t = {False: [], True: []}
    for r in range(8):
        for v in ((False, True, True, False) if r % 2 else (True, False, False, True)):
            on(v); f(); C.synchronize(); s = time.perf_counter()
            for _ in range(40): f()
            C.synchronize(); t[v].append((time.perf_counter() - s) / 40 * 1e3)
    m = {v: (round(st.median(q), 4), round(min(q), 4), round(max(q), 4)) for v, q in t.items()}; res.append((N, K, same, m[False], m[True])); print("DQ", N, K, "same bits", same, "ms old", m[False], "new", m[True], "new/old", round(m[True][0] / m[False][0], 3), flush = True)
if len(sys.argv) > 1: json.dump(res, open(sys.argv[1], "w"))
