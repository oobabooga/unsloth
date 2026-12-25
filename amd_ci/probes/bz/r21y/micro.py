"""Plain PyTorch, no Studio code: one new process runs ~45 small eager operations; per operation its time and the files the NVIDIA driver added to its cache.  micro.py CACHE_DIR"""
import json, os, sys, time
D = sys.argv[1]; os.makedirs(D, exist_ok=True); os.environ["CUDA_CACHE_PATH"] = D
import torch, torch.nn.functional as F
def files(): return {f: os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(D) for f in fs if f.endswith(".bin")}
t0 = time.perf_counter(); g = torch.Generator("cuda").manual_seed(0); x = torch.zeros(64, 64, device="cuda"); torch.cuda.synchronize(); init = time.perf_counter() - t0
b = torch.float16; q = torch.zeros(1, 4, 64, 16, device="cuda", dtype=b); im = torch.zeros(1, 4, 16, 16, device="cuda"); m = x > 0; from torch.nn.attention import sdpa_kernel, SDPBackend as S
def sd(k):
    with sdpa_kernel(k): return F.scaled_dot_product_attention(q, q, q)
OPS = {"randn": lambda: torch.randn(64, 64, device="cuda", generator=g), "matmul": lambda: x @ x, "to_half": lambda: x.to(b), "to_int8": lambda: x.to(torch.int8), "add": lambda: x + 1, "mul": lambda: x * 1.5, "gt": lambda: x > 0, "and": lambda: m & m, "where": lambda: torch.where(m, x, x + 1), "arange": lambda: torch.arange(64, device="cuda"), "cat": lambda: torch.cat([x, x], 1),
       "index": lambda: x[torch.arange(4, device="cuda")], "sum": lambda: x.sum(), "mean": lambda: x.mean(0), "amax": lambda: x.amax(0), "norm": lambda: x.norm(), "std": lambda: x.std(), "any": lambda: m.any(), "cumsum": lambda: x.cumsum(0), "sort": lambda: x.sort(0), "softmax": lambda: x.softmax(-1), "silu": lambda: F.silu(x), "gelu": lambda: F.gelu(x), "relu": lambda: F.relu(x), "sigmoid": lambda: x.sigmoid(), "tanh": lambda: x.tanh(), "exp": lambda: x.exp(), "cos": lambda: x.cos(), "pow": lambda: x.pow(3), "rsqrt": lambda: (x + 1).rsqrt(), "clamp": lambda: x.clamp(-1, 1), "round": lambda: x.round(), "addcmul": lambda: torch.addcmul(x, x, x), "layer_norm": lambda: F.layer_norm(x, (64,)), "group_norm": lambda: F.group_norm(im, 2), "conv": lambda: F.conv2d(im, torch.zeros(4, 4, 3, 3, device="cuda")), "upsample": lambda: F.interpolate(im, scale_factor=2), "bilinear": lambda: F.interpolate(im, scale_factor=2, mode="bilinear"), "pad": lambda: F.pad(im, (1, 1, 1, 1), mode="reflect"), "sdpa_eff": lambda: sd(S.EFFICIENT_ATTENTION), "sdpa_flash": lambda: sd(S.FLASH_ATTENTION), "sdpa_math": lambda: sd(S.MATH), "embedding": lambda: F.embedding(torch.zeros(4, dtype=torch.long, device="cuda"), x), "dropout": lambda: F.dropout(x, .5), "polar": lambda: torch.polar(x, x), "einsum": lambda: torch.einsum("ab,bc->ac", x, x), "topk": lambda: x.topk(3), "roll": lambda: x.roll(1, 0), "equal": lambda: torch.allclose(x, x)}
have = files(); n0 = len(have); rows = []; T = time.perf_counter()
for n, f in OPS.items():
    t = time.perf_counter()
    try: f(); torch.cuda.synchronize()
    except Exception as e: rows.append([n, "ERR " + repr(e)[:60], 0, 0]); continue
    s = time.perf_counter() - t; now = files(); new = [v for k, v in now.items() if k not in have]; have = now; rows.append([n, round(s, 3), len(new), round(sum(new) / 2**20, 2)])
print("MICRO " + json.dumps({"cache_before": n0, "init_s": round(init, 2), "ops_s": round(time.perf_counter() - T, 2), "new_files": sum(r[2] for r in rows), "new_mib": round(sum(r[3] for r in rows), 1), "threads": os.environ.get("CUDA_BINARY_LOADER_THREAD_COUNT"), "lff_off": os.environ.get("CUDA_DISABLE_FUNCTION_LAZY_FINALIZATION"), "rows": rows}), flush=True)
