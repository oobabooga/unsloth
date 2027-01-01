# q8.py : GGUF on a Radeon without Triton, 8 packed layers of 2560 x 9728, 512 tokens. main = whole weight at once, new = in pieces; in turns in one process
import os, statistics, time
os.environ["UNSLOTH_GGUF_TRITON"] = "0"
import unsloth, unsloth_zoo, torch
from unsloth.models import gguf_packed as gp
card = torch.cuda.is_available(); dev = "cuda" if card else "cpu"
print("TREE", unsloth.__file__, unsloth_zoo.__file__, torch.__version__, torch.cuda.get_device_name(0) if card else "cpu", "rocm", gp._ON_ROCM, "pieces", hasattr(__import__("unsloth_zoo.gguf_kernels.ops", fromlist = ["x"]), "_unpack_in_pieces"), flush = True)
from unsloth_zoo.gguf_kernels import ops as zo
NAME = "_zoo_unpacks_well" if hasattr(gp, "_zoo_unpacks_well") else "_zoo_unpacks_with_triton"; ARMS = {"main": lambda d: False, "new": lambda d: True}  # the one choice that the branch changes
N, K, D = (2560, 9728, torch.float16) if card else (256, 512, torch.float32); BLOCK = {"Q8_0": (8, 32, 34), "Q4_K": (12, 256, 144), "Q6_K": (14, 256, 210), "Q5_K": (13, 256, 176)}
used = {"n": 0}; real = zo._dequantize_without_triton
def counted(*a, **k): used["n"] += 1; return real(*a, **k)
zo._dequantize_without_triton = counted
if card: assert gp._ON_ROCM and hasattr(zo, "_unpack_in_pieces"), "no Radeon, or an older unsloth_zoo: nothing to compare"
for name, (kind, v, s) in BLOCK.items():
    g = torch.Generator().manual_seed(kind); layers = []
    for i in range(8):
        n, k = (N, K) if i % 2 else (K, N)
        p = torch.randint(0, 60, (n, k // v * s), dtype = torch.uint8, generator = g)
        layers.append(gp.UnslothGGUFLinear.from_packed(p.to(dev), kind, k, n, compute_dtype = D))
    x = torch.randn(1, 512, N, device = dev, dtype = D) * 1e-3
    def prompt():
        with torch.no_grad():
            y = x
            for l in layers: y = l.eval()(y); y = y / y.float().abs().amax().clamp_min(1e-6).to(D)
        return (y,)
    def train():
        y = z = x.detach().clone().requires_grad_()
        for l in layers: y = l.train()(y); y = y / y.detach().float().abs().amax().clamp_min(1e-6).to(D)
        y.float().sum().backward(); return y.detach(), z.grad
    for what, f in (("prompt", prompt), ("training step", train)):
        T, M, R, U = {a: [] for a in ARMS}, {}, {}, {}
        for i in range(12 if card else 3):
            for a in (list(ARMS) if i % 2 else list(ARMS)[::-1]):
                setattr(gp, NAME, ARMS[a]); used["n"] = 0
                if card: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); start = torch.cuda.memory_allocated()
                t = time.perf_counter(); r = f()
                if card: torch.cuda.synchronize()
                t = (time.perf_counter() - t) * 1e3; U[a] = used["n"]
                if card: M[a] = (torch.cuda.max_memory_allocated() - start) / 2**20
                if i: T[a].append(t)
                R[a] = [v.cpu() for v in r]; del r
        same = all(torch.equal(torch.nan_to_num(a), torch.nan_to_num(b)) for a, b in zip(R["main"], R["new"]))
        print(f"ROW {name} {what:14}" + "".join(f" | {a} {statistics.median(T[a]):7.2f} ms (min {min(T[a]):.2f}) {M.get(a, 0):5.0f} MiB, zoo {U[a]}x" for a in ARMS), "| same", same, flush = True); assert same
    del layers
print("DONE", flush = True)
