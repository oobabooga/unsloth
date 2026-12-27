"""Radeon: every GGUF type unpacked to bf16 by dequantize_kernel as today and with other tiles. dqall.py OUT.json"""
import json, os, re, statistics as st, sys, time
import torch, triton
from unsloth_zoo.gguf_kernels import ops as o, triton_kernels as tk
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, GGML_BLOCK, ggml_row_bytes
from unsloth_zoo.gguf_kernels.testing import random_packed
C = torch.cuda; NM = {v: k for k, v in vars(T).items() if isinstance(v, int) and k[0] != "_"}; res = []; T0 = time.time(); LIMIT = float(os.environ.get("LIMIT_S", 900)); new = hasattr(o, "_dense_q4_k")
print("DA", C.get_device_name(), torch.__version__, triton.__version__, flush = True)
def scratch(h):
    b = h.asm["hsaco"]; q = 0
    for m in re.finditer(rb"\.private_segment_fixed_size", b): i = m.end(); t = b[i]; q = max(q, t if t < 0x80 else int.from_bytes(b[i + 1:i + 1 + {0xcc: 1, 0xcd: 2, 0xce: 4, 0xcf: 8}[t]], "big"))
    return q
ORD = ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "Q3_K", "Q2_K", "IQ4_XS", "IQ3_XXS", "IQ2_XXS", "MXFP4", "Q5_1", "Q4_0", "Q5_0", "IQ4_NL", "Q2_0", "Q4_1", "IQ1_S", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ1_M", "TQ1_0", "TQ2_0")
for n in ORD:
    if not hasattr(T, n) or time.time() - T0 > LIMIT: continue
    t = getattr(T, n); qk, bs = GGML_BLOCK[t]; N, K = 4096, 4096; p = random_packed(t, N, K, seed = 1, special = False, device = "cuda").reshape(N, -1).contiguous(); rb = ggml_row_bytes(t, K); out = torch.empty(N, K, dtype = torch.bfloat16, device = "cuda"); tab = o._table(p.device); nb0 = max(1, 256 // qk)
    def go(v):
        BR, NB, SP, w, pair = v; kw = dict(PAIR_Q4_K = True) if pair else {}
        return tk.dequantize_kernel[(-(-N // BR), -(-(K // qk) // NB))](p, out, tab, N, K, rb, TYPE = t, QK = qk, BS = bs, BLOCK_R = BR, NB = NB, SPLIT = SP, num_warps = w, enable_fp_fusion = False, **kw)
    now = (16, nb0, True, 4, False); V = [now] + [(BR, NB, SP, w, False) for BR, NB in ((8, nb0), (16, nb0 // 2), (8, nb0 * 2), (4, nb0 * 4), (2, nb0 * 8), (1, nb0 * 16), (1, nb0 * 8), (2, nb0 * 4), (4, nb0 * 2), (2, nb0 * 16), (1, nb0 * 4)) for SP in (True, False) for w in (4,) if NB > 0 and NB * qk <= K and (BR, NB, SP, w, False) != now] + ([(16, 1, True, 4, True)] if new and n == "Q4_K" else [])
    go(now); ref = out.clone(); ok = []
    for v in V:
        try: h = go(v); out.zero_(); go(v); ok.append((v, scratch(h), torch.equal(out, ref)))
        except Exception as e: print("DA FAIL", n, v, type(e).__name__, str(e)[:80], flush = True)
    R = {v: [] for v, _, _ in ok}; R["now2"] = []
    for r in range(4):
        for v in (list(R) if r % 2 else list(R)[::-1]):
            q = now if v == "now2" else v; go(q); C.synchronize(); s = time.perf_counter()
            for _ in range(20): go(q)
            C.synchronize(); R[v].append((time.perf_counter() - s) / 20 * 1e3)
    m = {k: st.median(v) for k, v in R.items()}; b = sorted((m[v], v, s, e) for v, s, e in ok)[:4]; s0 = next(s for v, s, _ in ok if v == now); res.append(dict(type = n, now = m[now], now2 = m["now2"], scratch = s0, all = [(list(v), m[v], s, e) for v, s, e in ok]))
    print("DA", n, "now", round(m[now], 3), round(m["now2"], 3), "scratch", s0, "best", [(round(a, 3), v, "scr", s, "same" if e else "DIFF") for a, v, s, e in b], "x", round(m[now] / b[0][0], 2), flush = True); json.dump(res, open(sys.argv[1], "w"))
print("DADONE", flush = True)
