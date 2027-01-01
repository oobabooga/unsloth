# zgt.py : unpacking GGUF with PyTorch operations, Unsloth's decoders (new) against one value at a time (main), in turns in one process
import os, statistics, sys, time
os.environ["UNSLOTH_GGUF_TRITON"] = "0"
import torch
import unsloth, unsloth_zoo
import unsloth.kernels.gguf_reference as core
from unsloth_zoo.gguf_kernels import GGML_BLOCK, GGML_TYPE_NAMES, dequantize_gguf, gguf_grouped_mm, gguf_linear, ops
NAME = "unsloth.kernels.gguf_reference"; card = torch.cuda.is_available(); dev = "cuda" if card else "cpu"
print("TREE", unsloth.__file__, unsloth_zoo.__file__, torch.__version__, torch.cuda.get_device_name(0) if card else "cpu", hasattr(ops, "_dequantize_without_triton"), ops._triton_ok(torch.zeros(1, device = dev)), flush = True)
assert hasattr(ops, "_dequantize_without_triton")
ARMS = {"main": None, "1M": 1 << 20, "new": 1 << 21, "4M": 1 << 22, "whole": 1 << 40}; assert ops._TORCH_UNPACK_VALUES == ARMS["new"]
def arm(a):
    sys.modules[NAME] = core if ARMS[a] else None
    if ARMS[a]: ops._TORCH_UNPACK_VALUES = ARMS[a]
def one(f):
    if card: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start = torch.cuda.memory_allocated()
    t = time.perf_counter(); r = f()
    if card: torch.cuda.synchronize()
    t = (time.perf_counter() - t) * 1e3; m = (torch.cuda.max_memory_allocated() - start) / 2**20 if card else 0
    return t, m, r
def both(tag, f, n = 7 if card else 3):
    T, M, R, names = {a: [] for a in ARMS}, {}, {}, list(ARMS)
    for i in range(n + 1):
        for a in (names if i % 2 else names[::-1]):
            arm(a); t, M[a], r = one(f); R[a] = r
            if i: T[a].append(t)
            del r
    same = all(torch.equal(torch.nan_to_num(x), torch.nan_to_num(y)) for a in names for x, y in zip(R["main"], R[a]))
    print(f"ROW {tag:28}" + "".join(f" | {a} {statistics.median(T[a]):8.2f} ms {M[a]:5.0f} MiB" for a in names) + f" | same {same}", flush = True); assert same, tag
def pack(kind, rows, cols):
    v, s = GGML_BLOCK[kind]; g = torch.Generator().manual_seed(kind)
    return torch.randint(0, 64, (rows, cols // v * s), dtype = torch.uint8, generator = g).to(dev)
S = 4096 if card else 1024
for kind in sorted(set(GGML_BLOCK) - set(ops._PASSTHROUGH)):
    p = pack(kind, S, S); both(f"{GGML_TYPE_NAMES[kind]} {S} x {S}", lambda: (dequantize_gguf(p, kind, (S, S), torch.float16),)); del p
for kind in (ops.T.Q4_K, ops.T.Q8_0):
    p = pack(kind, S // 8 * 32, S // 2); x = torch.randn(2048, S // 2, device = dev, dtype = torch.float16 if card else torch.float32) * 1e-3; c = torch.full((32,), 64, device = dev)
    both(f"{GGML_TYPE_NAMES[kind]} 32 experts", lambda: (gguf_grouped_mm(x, p, kind, (32, S // 8, S // 2), c),))
    q = p[:S // 2]
    def train():
        y = x.detach().requires_grad_(); o = gguf_linear(y, q, kind, (S // 2, S // 2)); o.sum().backward(); return o.detach(), y.grad
    both(f"{GGML_TYPE_NAMES[kind]} linear, both ways", train); del p, q, x
print("DONE", flush = True)
