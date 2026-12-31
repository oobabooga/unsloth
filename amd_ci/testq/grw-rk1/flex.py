# backward tiles of torch's flex_attention at head_dim 256 (Gemma 3): 16 (ours on Radeon today) against 32, 64 and torch's own choice. One process per tile, bf16, step = forward + backward
import os, sys, time, statistics as st
os.environ["UNSLOTH_FLEX_TUNED_BACKWARD"] = "0"
import torch, unsloth
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
tile, warps, H, KV, L, hd = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]); dev = "cuda"; torch.manual_seed(0)
o = {} if tile == 0 else dict(kernel_options = {**{f"bwd_{n}": tile for n in ("BLOCK_M1", "BLOCK_N1", "BLOCK_M2", "BLOCK_N2")}, "bwd_num_stages": 1, "bwd_num_warps": warps})
f = torch.compile(lambda q, k, v, m: flex_attention(q, k, v, block_mask = m, **o)); m = create_block_mask(lambda b, h, q, k: q >= k, None, None, L, L, device = dev); r = H // KV
def make(dt): torch.manual_seed(0); return [torch.randn(2, n, L, hd, device = dev).to(torch.bfloat16).to(dt).requires_grad_() for n in (H, KV, KV)]
w = torch.randn(2, H, L, hd, device = dev)
def run(q, k, v, fn): q.grad = k.grad = v.grad = None; a = fn(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1)); (a * w.to(a.dtype)).sum().backward(); return a
x = make(torch.bfloat16); a = run(*x, lambda q, k, v: f(q, k, v, m)); y = make(torch.float32); b = run(*y, lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal = True))
e = [float((s.float() - t).norm() / t.norm()) for s, t in zip([a.detach()] + [z.grad for z in x], [b.detach()] + [z.grad for z in y])]; del y, b, a
T = []
for i in range(24): torch.cuda.synchronize(); t = time.perf_counter(); run(*x, lambda q, k, v: f(q, k, v, m)); torch.cuda.synchronize(); T.append((time.perf_counter() - t) * 1e3)
T = sorted(T[4:]); print("FLEXMS tile", tile or "torch", "warps", warps, "heads", H, KV, "tokens", L, "dim", hd, "ms", round(st.median(T), 2), "iqr", round(T[5], 2), round(T[15], 2), "error %", [round(100 * z, 3) for z in e], flush = True)
