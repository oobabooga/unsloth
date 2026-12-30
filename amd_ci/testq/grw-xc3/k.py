# k.py TAG : only the kernel that died (dX of the LoRA A of `down`: 131,072 rows x 16 @ 8 x 16 x 64), launched N times with new random routes, a wait after each.
# ARENA=1: all operands lie in the middle of one 3 GB block, so an ordinary overrun can never leave mapped memory; what lies around them is compared at the end
import os, sys, time, textwrap, tempfile, importlib.util, torch
tag = sys.argv[1]; e = lambda k, d: int(os.environ.get(k, d)); src = os.path.join(os.path.dirname(importlib.util.find_spec("unsloth_zoo").origin), "temporary_patches", "moe_grouped_fp16.py")
s = open(src).read(); d = tempfile.mkdtemp(); open(d + "/gk.py", "w").write("import triton\nimport triton.language as tl\n" + textwrap.dedent(s[s.index("    @triton.jit\n    def _grouped_gemm_kernel("):s.index("def _disable(exc)")])); sys.path.insert(0, d); import gk
E, M, K, N, L = 8, e("ROWS", 131072), e("K", 16), e("N", 64), e("LAUNCHES", 6000); BM, BN, BK, W, S = e("BM", 32), e("BN", 64), e("BK", 16), e("WARPS", 4), e("STAGES", 2); ends = e("ENDS", 1) == 1; dev = "cuda"; bf = torch.bfloat16
torch.cuda.init(); g = torch.Generator().manual_seed(e("SEED", 1))
if e("ARENA", 0):
    big = torch.full((3 << 29,), 1.5, dtype = bf, device = dev); at = [200 << 20]
    def new(n): o = at[0]; at[0] += n + (100 << 20); return big[o:o + n], (o, n)
else:
    def new(n): return torch.empty(n, dtype = bf, device = dev), None
(a, ra), (b, rb), (c, rc) = new(M * K), new(E * N * K), new(M * N); a = a.view(M, K); b = b.view(E, N, K); c = c.view(M, N); a.normal_(); b.normal_()
G = torch.randn(M, 16, device = dev, dtype = bf); X = torch.randn(M, 256, device = dev, dtype = bf); DW = torch.empty(E, 16, 256, device = dev, dtype = bf); t0 = time.time(); others = set()
def procs():
    try: return set(os.listdir("/sys/class/kfd/kfd/proc")) - {str(os.getpid())}
    except OSError: return set()
i = 0
try:
    for i in range(L):
        if i % 50 == 0:
            p = torch.softmax(torch.randn(E, generator = g), 0); n = torch.bincount(torch.multinomial(p, M, replacement = True, generator = g), minlength = E); cum = (n.cumsum(0) if ends else n).to(dev, torch.int32); others |= procs()
            ref = None
        if e("AFTER", 0): gk._grouped_wgrad_kernel[(E, 1, 2)](G, X, DW, cum, E, 16, 256, 16, 256, 4096, 256, 1, IEEE = False, E_POW2 = 8, BLOCK_M = 32, BLOCK_N = 16, BLOCK_K = 128, ENDS = ends, num_warps = 4, num_stages = 3, enable_fp_fusion = True)
        gk._grouped_gemm_kernel[(-(-M // BM) + E, -(-N // BN))](a, b, c, cum, a, a, a, b, c, E, 0, E, N, K, 0, 1.0, K, 1, N * K, 1, K, N, 0, 0, 0, 0, 0, 0, A_MODE = 0, ROW_SCALE = False, HAS_BIAS = False, IEEE = False, E_POW2 = 8, BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, ENDS = ends, GROUP_M = 0, EVEN_K = e("EVEN", 1) == 1, num_warps = W, num_stages = S, enable_fp_fusion = True)
        torch.cuda.synchronize()
        if i % 50 == 0: ref = c.clone(); assert bool(torch.isfinite(c).all())
        elif i % 50 == 49 and not torch.equal(ref, c): print("DIFFERENT RESULT", tag, "launch", i, int((ref != c).sum()), "values", flush = True)
    r = ""
    if e("ARENA", 0):
        k = torch.ones(big.numel(), dtype = torch.bool, device = dev)
        for o, n in (ra, rb, rc): k[o:o + n] = False
        r = f"written outside: {int(((big != 1.5) & k).sum())}"
    print("OKAY", tag, L, "launches", round(time.time() - t0, 1), "s", r, "other GPU programs seen", len(others), flush = True)
except Exception as x: print("DIED", tag, "launch", i, "after", round(time.time() - t0, 1), "s", type(x).__name__, str(x)[:80].replace("\n", " "), "other GPU programs seen", len(others), flush = True); os._exit(9)
os._exit(0)
