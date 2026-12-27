"""Radeon: every GGUF type unpacked to bf16 by dequantize_kernel as today and with other tiles. dqall.py OUT.json"""
import json, os, re, statistics as st, sys, time
import torch, triton
from unsloth_zoo.gguf_kernels import ops as o, triton_kernels as tk
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, GGML_BLOCK, ggml_row_bytes
from unsloth_zoo.gguf_kernels.testing import random_packed
C = torch.cuda; NM = {v: k for k, v in vars(T).items() if isinstance(v, int) and k[0] != "_"}; res = []; T0 = time.time(); LIMIT = float(os.environ.get("LIMIT_S", 900)); new = hasattr(o, "_dense_q4_k")
print("DZ", C.get_device_name(), torch.__version__, triton.__version__, flush = True)
def scratch(h):
    b = h.asm["hsaco"]; q = 0
    for m in re.finditer(rb"\.private_segment_fixed_size", b): i = m.end(); t = b[i]; q = max(q, t if t < 0x80 else int.from_bytes(b[i + 1:i + 1 + {0xcc: 1, 0xcd: 2, 0xce: 4, 0xcf: 8}[t]], "big"))
    return q
ORD = tuple(os.environ["TYPES"].split(",")) if os.environ.get("TYPES") else ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q3_K", "Q2_K", "IQ4_XS", "IQ3_XXS", "IQ2_XXS", "MXFP4", "Q5_1", "Q4_0", "Q5_0", "IQ4_NL", "Q2_0", "Q4_1", "IQ1_S", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ1_M", "TQ1_0", "TQ2_0")
SZ = ((256, 512), (512, 1024), (1024, 1024), (1024, 2048), (2048, 2048), (2560, 2560), (4096, 1024), (4096, 2048), (16384, 512), (512, 16384), (4096, 4096), (2560, 10240), (10240, 2560), (6144, 6144), (4096, 14336), (6144, 24576), (24576, 6144))
for n in ORD:
    t = getattr(T, n); qk, bs = GGML_BLOCK[t]; nb0 = max(1, 256 // qk)
    for N, K in SZ:
        if time.time() - T0 > LIMIT: print("DZ LIMIT", n); break
        p = random_packed(t, N, K, seed = 1, special = False, device = "cuda").reshape(N, -1).contiguous(); rb = ggml_row_bytes(t, K); out = torch.empty(N, K, dtype = torch.bfloat16, device = "cuda"); tab = o._table(p.device)
        def go(v):
            BR, NB, SP, pair = v; kw = dict(PAIR_Q4_K = True) if pair else {}
            return tk.dequantize_kernel[(-(-N // BR), -(-(K // qk) // NB))](p, out, tab, N, K, rb, TYPE = t, QK = qk, BS = bs, BLOCK_R = BR, NB = NB, SPLIT = SP, num_warps = 4, enable_fp_fusion = False, **kw)
        now = (16, nb0, True, False); V = [now, (1, 2048 // qk, True, False), (2, 1024 // qk, True, False), (2, 2048 // qk, True, False), (1, 4096 // qk, True, False)] + ([(16, 1, True, True)] if new and n == "Q4_K" else [])
        go(now); ref = out.clone(); same = []
        for v in V[1:]: out.zero_(); go(v); same.append(torch.equal(out, ref))
        R = {v: [] for v in V}; R["now2"] = []; k = max(5, min(60, int(4e8 / (N * K))))
        for r in range(6):
            for v in (list(R) if r % 2 else list(R)[::-1]):
                q = now if v == "now2" else v; go(q); C.synchronize(); s = time.perf_counter()
                for _ in range(k): go(q)
                C.synchronize(); R[v].append((time.perf_counter() - s) / k * 1e3)
        m = {v: st.median(q) for v, q in R.items()}; res.append(dict(type = n, N = N, K = K, same = all(same), ms = {str(v): m[v] for v in m})); print("DZ", n, N, K, "now", round(m[now], 4), "again", round(m["now2"] / m[now], 2), {"_".join(str(int(z)) for z in v): round(m[v] / m[now], 2) for v in V[1:]}, "" if all(same) else "DIFFERENT BITS", flush = True); json.dump(res, open(sys.argv[1], "w")); del p, out, ref
print("DZDONE", flush = True)
