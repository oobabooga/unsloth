# k.py TAG : only the kernel that died (dX of the LoRA A of `down`: 131,072 rows x 16 @ 8 x 16 x 64), launched N times with new random routes, a wait after each.
# ARENA=1: all operands lie in the middle of one 3 GB block, so an ordinary overrun can never leave mapped memory; what lies around them is compared at the end
import os, sys, time, textwrap, tempfile, importlib.util, torch
tag = sys.argv[1]; e = lambda k, d: int(os.environ.get(k, d)); src = os.path.join(os.path.dirname(importlib.util.find_spec("unsloth_zoo").origin), "temporary_patches", "moe_grouped_fp16.py")
s = open(src).read(); d = tempfile.mkdtemp(); open(d + "/gk.py", "w").write("import triton\nimport triton.language as tl\n" + textwrap.dedent(s[s.index("    @triton.jit\n    def _grouped_gemm_kernel("):s.index("def _disable(exc)")])); sys.path.insert(0, d); import gk
if os.environ.get("UNSLOTH_TRITON_DUAL_ISSUE_FIX") != "0":
    q = importlib.util.spec_from_file_location("dual", os.path.join(os.path.dirname(importlib.util.find_spec("unsloth").origin), "_triton_dual_issue.py")); D = importlib.util.module_from_spec(q); q.loader.exec_module(D); assert D.install()
E, M, K, N, L = e("E", 8), e("ROWS", 131072), e("K", 16), e("N", 64), e("LAUNCHES", 3000); BM, BN, BK, W, S = e("BM", 32), e("BN", 64), e("BK", 16), e("WARPS", 4), e("STAGES", 2); ends = e("ENDS", 1) == 1; dev = "cuda"; bf = torch.bfloat16
torch.cuda.init(); g = torch.Generator().manual_seed(e("SEED", 1))
import ctypes
class Ev(ctypes.Structure): _fields_ = [("type", ctypes.c_uint32), ("agent", ctypes.c_uint64), ("va", ctypes.c_uint64), ("why", ctypes.c_uint32)]
torch.zeros(1, device = dev); WHERE = {}
@ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.POINTER(Ev), ctypes.c_void_p)
def fault(ev, _):
    ev = ev.contents; near = sorted((min(abs(ev.va - lo), abs(ev.va - hi)) if not lo <= ev.va < hi else 0, n, hex(ev.va - lo), hex(ev.va - hi)) for n, (lo, hi) in WHERE.items())[:3]
    print("FAULTAT", tag, "event", ev.type, hex(ev.va), "reason", ev.why, "| nearest (distance, operand, from its start, from its end)", near, flush = True); return 0
so = next(l.split()[-1] for l in open("/proc/self/maps") if "libhsa-runtime64" in l); print("HANDLER", ctypes.CDLL(so).hsa_amd_register_system_event_handler(fault, None), so[-60:], flush = True)
OUT = os.environ.get("OUT", "abcn"); PRE, POST = e("PRE", 0) << 19, e("POST", 0) << 19; big = torch.full((3 << 29,), 1.5, dtype = bf, device = dev); at = [200 << 20]; hold = []   # OUT: the operands that get an allocation of their own; PRE / POST: MiB of mapped memory before / behind it
def new(n, name):
    if name in OUT: t = torch.empty(n + PRE + POST, dtype = bf, device = dev); hold.append(t); r = t[PRE:PRE + n]; WHERE["block of " + name] = (t.data_ptr(), t.data_ptr() + 2 * t.numel())
    else: o = at[0]; at[0] += n + (100 << 20); r = big[o:o + n]
    WHERE[name] = (r.data_ptr(), r.data_ptr() + 2 * n); return r
a, b, c, cnt = new(M * K, "a").view(M, K), new(E * N * K, "b").view(E, N, K), new(M * N, "c").view(M, N), new(512, "n").view(torch.int32); a.normal_(); b.normal_(); c.zero_() if e("TOUCH", 0) else None; WHERE["arena"] = (big.data_ptr(), big.data_ptr() + 2 * big.numel())
torch.cuda.synchronize(); time.sleep(e("NAP", 0))
G = torch.randn(M, 16, device = dev, dtype = bf); X = torch.randn(M, 256, device = dev, dtype = bf); DW = torch.empty(E, 16, 256, device = dev, dtype = bf); t0 = time.time(); others = set(); print("AT", {k: (hex(x), hex(y)) for k, (x, y) in WHERE.items()}, flush = True)
def procs():
    try: return set(os.listdir("/sys/class/kfd/kfd/proc")) - {str(os.getpid())}
    except OSError: return set()
i = 0; HITS = [0]
try:
    if e('WARM', 0):
        p = torch.softmax(torch.randn(E, generator = g), 0); cnt[:E] = torch.bincount(torch.multinomial(p, M, replacement = True, generator = g), minlength = E).cumsum(0).to(dev, torch.int32); cum = cnt[:E]
        for _ in range(5): gk._grouped_gemm_kernel[(-(-M // BM) + E, -(-N // BN))](a, b, c, cum, a, a, a, b, c, E, 0, E, N, K, 0, 1.0, K, 1, N * K, 1, K, N, 0, 0, 0, 0, 0, 0, A_MODE = 0, ROW_SCALE = False, HAS_BIAS = False, IEEE = False, E_POW2 = E, BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, ENDS = ends, GROUP_M = 0, EVEN_K = e("EVEN", 1) == 1, num_warps = W, num_stages = S, enable_fp_fusion = True)
        torch.cuda.synchronize(); T = []
        for r in range(L): torch.cuda.synchronize(); q = time.perf_counter(); gk._grouped_gemm_kernel[(-(-M // BM) + E, -(-N // BN))](a, b, c, cum, a, a, a, b, c, E, 0, E, N, K, 0, 1.0, K, 1, N * K, 1, K, N, 0, 0, 0, 0, 0, 0, A_MODE = 0, ROW_SCALE = False, HAS_BIAS = False, IEEE = False, E_POW2 = E, BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, ENDS = ends, GROUP_M = 0, EVEN_K = e("EVEN", 1) == 1, num_warps = W, num_stages = S, enable_fp_fusion = True); torch.cuda.synchronize(); T.append(1000 * (time.perf_counter() - q))
        T.sort(); print('TIME', tag, 'median ms', round(T[len(T) // 2], 4), 'low', round(T[len(T) // 20], 4), flush = True); os._exit(0)
    for i in range(L):
        if i % 50 == 0:
            p = torch.softmax(torch.randn(E, generator = g), 0); n = torch.bincount(torch.multinomial(p, M, replacement = True, generator = g), minlength = E); cnt[:E] = (n.cumsum(0) if ends else n).to(dev, torch.int32); cum = cnt[:E]
            ref = None
        if e("AFTER", 0): gk._grouped_wgrad_kernel[(E, 1, 2)](G, X, DW, cum, E, 16, 256, 16, 256, 4096, 256, 1, IEEE = False, E_POW2 = 8, BLOCK_M = 32, BLOCK_N = 16, BLOCK_K = 128, ENDS = ends, num_warps = 4, num_stages = 3, enable_fp_fusion = True)
        gk._grouped_gemm_kernel[(-(-M // BM) + E, -(-N // BN))](a, b, c, cum, a, a, a, b, c, E, 0, E, N, K, 0, 1.0, K, 1, N * K, 1, K, N, 0, 0, 0, 0, 0, 0, A_MODE = 0, ROW_SCALE = False, HAS_BIAS = False, IEEE = False, E_POW2 = E, BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, ENDS = ends, GROUP_M = 0, EVEN_K = e("EVEN", 1) == 1, num_warps = W, num_stages = S, enable_fp_fusion = True)
        torch.cuda.synchronize()
        if e("DBG", 0):
            q0 = (c.data_ptr() - big.data_ptr()) // 2; T_ = M // BM + E; n_ = n.tolist(); ends_ = n.cumsum(0).tolist(); tl_ = [-(-q // BM) for q in n_]; te_ = [sum(tl_[:j + 1]) for j in range(E)]; nt = te_[-1]
            ex = torch.tensor([sum(q <= t_ for q in te_) for t_ in range(nt)]); wend = torch.tensor(ends_)[ex]; wts = torch.tensor(te_)[ex] - torch.tensor(tl_)[ex]; wcnt = torch.tensor(n_)[ex]; want = torch.stack([wend, (torch.arange(nt) - wts) * BM + wend - wcnt, wts, wcnt], 1)
            bad = 0
            for place in (0, 1):
                o_ = q0 + (0x1000000 + place * 0x1000000) // 2; v = big[o_:o_ + T_ * 128 * 8].view(torch.int32).view(T_, 128, 4)[:nt].cpu().long(); w = (v != want[:, None]).any(-1); bad += int(w.sum())
                o_ = q0 + (0x3000000 + place * 0x400000) // 2; sg = big[o_:o_ + T_ * 4 * 32].view(torch.int32).view(T_, 4, 16)[:nt, :, :13].cpu(); mode = sg.view(-1, 13).mode(0).values; sb = (sg[:, :, 1:] != mode[1:]).any(-1)
                print("PLACE", place, tag, "launch", i, "tiles", nt, "lanes wrong", int(w.sum()), "in tiles", int(w.any(1).sum()), "waves", int(w.view(nt, 4, 32).any(-1).sum()), "| scalars usual", [hex(z & 0xffffffff) for z in mode.tolist()], "waves with other scalars", int(sb.sum()), flush = True)
                for t_, l_ in w.nonzero()[:: max(1, int(w.sum()) // 8)][:8].tolist(): print("  WRONG tile", t_, "lane", l_, "want", want[t_].tolist(), "got", [hex(z & 0xffffffff) for z in v[t_, l_].tolist()], "lanes wrong in this wave", int(w[t_, l_ // 32 * 32:l_ // 32 * 32 + 32].sum()), flush = True)
                for t_, w_ in sb.nonzero()[:4].tolist(): print("  SCALARS tile", t_, "wave", w_, [hex(z & 0xffffffff) for z in sg[t_, w_].tolist()], flush = True)
            HITS[0] += bad > 0
            if HITS[0] >= 3 or i >= e("LOOKS", 40): break
        if i % 50 == 0: ref = c.clone(); assert bool(torch.isfinite(c).all())
        elif i % 50 == 49 and not torch.equal(ref, c): print("DIFFERENT RESULT", tag, "launch", i, int((ref != c).sum()), "values", flush = True)
    r = ""
    print("OKAY", tag, L, "launches", round(time.time() - t0, 1), "s", r, "other GPU programs seen", len(others), flush = True)
except Exception as x: print("DIED", tag, "launch", i, "after", round(time.time() - t0, 1), "s", type(x).__name__, str(x)[:80].replace("\n", " "), "other GPU programs seen", len(others), flush = True); time.sleep(0.3); os._exit(9)
os._exit(0)
