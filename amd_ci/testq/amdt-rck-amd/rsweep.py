"""Radeon: fastest tile per packed expert format, direction and rows per expert. rsweep.py OUT.json [warm I N]
warm I N compiles its share of the kernels into the Triton cache on tiny inputs; the main process then only times."""
import json, math, os, statistics as st, subprocess, sys, time, collections
os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import torch, triton
from unsloth_zoo.gguf_kernels import ops as o, triton_kernels as tk
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, GGML_BLOCK, ggml_row_bytes
from unsloth_zoo.gguf_kernels.testing import random_packed
from unsloth_zoo import mxfp4_gemm as mx, packed_experts as pe
OUT = sys.argv[1]; WARM = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 2 else None; bf = torch.bfloat16; D = "cuda"; E = 128; T0 = time.time()
NM = {v: k for k, v in vars(T).items() if isinstance(v, int) and k[0] != "_"}
SH = {"up": (1024, 2048), "down": (2048, 512)}   # (N, K) of W: out, in
if os.environ.get("SHAPES"): SH = {k: tuple(v) for k, v in json.loads(os.environ["SHAPES"]).items()}
ROWS = [int(r) for r in os.environ.get("ROWS", "8,16,32,64,128,192").split(",")]
SMALL = [T.MXFP4, T.Q8_0, T.Q5_1, T.Q4_0, T.IQ4_NL, T.Q5_0, T.Q2_0]
BIG = [T.Q4_K, T.Q5_K, T.Q6_K, T.IQ4_XS, T.IQ2_XXS, T.IQ3_XXS, T.IQ1_S, T.IQ2_XS, T.IQ2_S, T.IQ3_S, T.Q2_K, T.Q3_K]
UN = {T.MXFP4: (0, 1, 2), T.IQ1_S: (0, 1), T.IQ2_XXS: (0, 1), T.IQ2_XS: (0, 1), T.IQ2_S: (0, 1), T.IQ3_XXS: (0, 1, 2), T.IQ3_S: (0, 1), T.Q4_K: (0, "p"), T.Q5_K: (0, "p")}
if os.environ.get("MORE"): SMALL += [T.Q4_1]; BIG += [T.IQ1_M, T.TQ1_0, T.TQ2_0]   # the rest of the 32- and 256-value blocks
FMTS = [("gguf", t) for t in SMALL[:3] + BIG[:3]] + [("mxfp4", None), ("nvfp4", None), ("mxfp8", None)] + [("gguf", t) for t in SMALL[3:] + BIG[3:]]
if os.environ.get("ONLY"): FMTS = [f for f in FMTS if (NM.get(f[1]) if f[0] == "gguf" else f[0]) in os.environ["ONLY"].split(",")]
BMS = {8: (16, 32), 16: (16, 32), 24: (16, 32, 64), 32: (16, 32, 64), 48: (32, 64, 128), 64: (32, 64, 128), 256: (64, 128), 96: (64, 128), 128: (64, 128), 192: (64, 128, 256), 384: (64, 128, 256)}
def name(f): return NM[f[1]] if f[0] == "gguf" else f[0]
def tiles(f, bm):
    big = f[0] == "gguf" and GGML_BLOCK[f[1]][0] >= 256
    for pr in (16, 32, 64, 128) if big else (32, 64, 128):
        for kv in ((256,) if big else (64, 128, 256)):
            if pr * kv > 128 * 128 * 2 or bm * kv > 128 * 128 * 2 or bm * pr > 128 * 128: continue
            for w in (4,) if bm == 16 else (8,) if bm == 256 else (4, 8):
                for u in UN.get(f[1], (0,)) if f[0] == "gguf" else (0, 1) if f[0] == "mxfp4" else (0,): yield (bm, pr, kv, w, u)
ORDERS = [int(v) for v in os.environ.get("ORDERS", "0").split(",")]
_tiles = tiles
def tiles(f, bm):
    for t in _tiles(f, bm):
        if f[1] in (T.Q4_K, T.Q5_K) and t[4] != "p" and ORDERS != [0]: continue
        if f[1] == T.MXFP4 and t[4] != 2 and ORDERS != [0]: continue
        if f[1] in UN and f[1] not in (T.Q4_K, T.Q5_K, T.MXFP4) and t[4] == 0 and ORDERS != [0]: continue
        for v in ORDERS: yield (*t, v)
def counts_of(per, skew = True):
    if not skew: return torch.full((E,), per, dtype = torch.int32)
    a = 0.3
    for _ in range(60):
        w = 1 / torch.arange(1, E + 1).double() ** a; s = float((w / w.sum())[:E // 10].sum())
        if abs(s - 0.4) < 0.002: break
        a += (0.4 - s)
    c = (w / w.sum() * per * E).floor().int(); r = per * E - int(c.sum()); c[:r] += 1
    return c[torch.randperm(E, generator = torch.Generator().manual_seed(per))]
def stack(f, sh):
    N, K = sh
    if f[0] == "gguf": return random_packed(f[1], 4 * N, K, seed = 1, special = False, device = D).view(4, N, -1).repeat(E // 4, 1, 1).contiguous()
    g = torch.Generator(D).manual_seed(1); w = torch.randn(4, N, K, generator = g, device = D) * 0.05; p = getattr(pe, "quantize_experts_" + f[0])(w.to(bf), bf, transposed = False); rep = lambda t: t.as_subclass(torch.Tensor).repeat(E // 4, *[1] * (t.dim() - 1)).contiguous()
    return (rep(p.data), rep(p.mxfp4_scales)) if f[0] == "mxfp4" else (rep(p.data), rep(p.packed_scales), rep(p.packed_global) if p.packed_global is not None else None)
LAST = [None]; SCR = {}
def scratch():   # bytes of scratch per lane of the kernel launched last (register spills)
    import re
    b = LAST[0].asm["hsaco"]; q = 0
    for m in re.finditer(rb"\.private_segment_fixed_size", b):
        i = m.end(); t = b[i]; q = max(q, t if t < 0x80 else int.from_bytes(b[i + 1:i + 1 + {0xcc: 1, 0xcd: 2, 0xce: 4, 0xcf: 8}[t]], "big"))
    return q
class Swap:   # turns the grid and sets N_FIRST
    def __init__(s, k): s.k, s.on = k, False
    def __getitem__(s, g):
        def go(*a, **c):
            LAST[0] = s.k[g[::-1]](*a, **c, N_FIRST = True) if s.on else s.k[g](*a, **c); return LAST[0]
        return go
tk.mm_kernel, mx._mxfp4_grouped_mm_kernel, mx._packed_grouped_mm_kernel = KS = [Swap(k) for k in (tk.mm_kernel, mx._mxfp4_grouped_mm_kernel, mx._packed_grouped_mm_kernel)]
def launch(f, x, p, sh, c, fwd, t, add = None):
    for k in KS: k.on = bool(t is not None and len(t) > 5 and t[5])
    return launch_(f, x, p, sh, c, fwd, t, add)
def launch_(f, x, p, sh, c, fwd, t, add = None):
    """t None: what main runs"""
    N, K = sh
    if t is None:
        if f[0] == "gguf": 
            if add is None: return o.gguf_grouped_mm(x, p, f[1], (E, N, K), c, transpose_b = fwd)
            with torch.no_grad(): return o._grouped_impl(x, p, f[1], (E, N, K), c, fwd, add)
        if f[0] == "mxfp4": return mx.mxfp4_grouped_mm(x, p[0], p[1], c, transpose_b = fwd, addend = add)
        return mx.packed_grouped_mm(x, *p, c, f[0], fwd, addend = add)
    BM, PR, KV, W, u, *nf = t; nf = bool(nf and nf[0]); outer, inner = (N, K) if fwd else (K, N); BN, BK = (PR, KV) if fwd else (KV, PR); M = x.shape[0]
    if f[0] == "mxfp4": return mx.mxfp4_grouped_mm(x, p[0], p[1], c, transpose_b = fwd, config = (BM, BN, BK, W, 3, bool(u)), addend = add)
    if f[0] != "gguf": return mx.packed_grouped_mm(x, *p, c, f[0], fwd, config = (BM, BN, BK, W, 3), addend = add)
    ty = f[1]; qk, bs = GGML_BLOCK[ty]; out = torch.empty(M, outer, dtype = x.dtype, device = x.device)
    tk.mm_kernel[(-(-M // BM) + min(E, M), -(-outer // BN))](x, p, out, x if add is None else add, c, x, o._table(x.device), M, outer, inner, E, N, ggml_row_bytes(ty, K), x.stride(0), out.stride(0),
        TYPE = ty, QK = qk, BS = bs, TRANS_B = fwd, GROUPED = True, E_POW2 = 1 << (E - 1).bit_length(), HAS_BIAS = 0 if add is None else 2 if BM == 16 else 3, HOST_SCHED = False, BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK,
        SPLIT = ty in o._SPLIT_MM, PAIR_Q4_K = u == "p", IQ_GROUPS = 0 if u == "p" else u, num_warps = W, num_stages = 3 if qk <= 64 else 2, enable_fp_fusion = True)
    return out
def all_kernels():
    for f in FMTS:
        for fwd in (True, False):
            for bm in sorted({b for r in ROWS for b in BMS[r]}):
                for t in tiles(f, bm): yield f, fwd, t
if WARM:
    i, n = WARM; todo = [k for j, k in enumerate(all_kernels()) if j % n == i]; bad = 0
    E_, cache = E, {}
    for f, fwd, t in todo:
        sh = (128, 512)
        if f not in cache: cache.clear(); cache[f] = stack(f, sh)
        c = torch.ones(E, dtype = torch.int32, device = D); x = torch.randn(E, sh[1] if fwd else sh[0], device = D).to(bf)
        try: launch(f, x, cache[f], sh, c, fwd, t)
        except Exception as e: bad += 1; print("WARM FAILED", name(f), fwd, t, type(e).__name__, str(e)[:120].replace("\n", " "), flush = True)
    torch.cuda.synchronize(); print("WARM", i, len(todo), "bad", bad, round(time.time() - T0), "s", flush = True); sys.exit(0)
print("SWEEP CARD", torch.cuda.get_device_name(), torch.__version__, triton.__version__, torch.cuda.get_device_capability(), "kernels", sum(1 for _ in all_kernels()), flush = True)
n = int(os.environ.get("PROCS", 16)); ps = [subprocess.Popen([sys.executable, __file__, OUT, "warm", str(i), str(n)]) for i in range(n)]; print("WARM rc", [p.wait() for p in ps], round(time.time() - T0), "s", flush = True)
def ms(fn, reps = 3):
    fn(); torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize(); k = max(2, min(20, int(0.015 / max(time.perf_counter() - t, 1e-5)))); s = []
    for _ in range(reps):
        t = time.perf_counter()
        for _ in range(k): fn()
        torch.cuda.synchronize(); s.append((time.perf_counter() - t) / k * 1e3)
    return round(st.median(s), 4)
out = []; DEAD = set()
for f in FMTS:
    t1 = time.time()
    for case, sh in SH.items():
        p = stack(f, sh); N, K = sh
        for fwd in (True, False):
            for per in ROWS:
                c = counts_of(per).to(D); M = int(c.sum()); x = (torch.randn(M, K if fwd else N, device = D) * 0.1).to(bf); rec, bad = {}, {}
                ref = launch(f, x, p, sh, c, fwd, None).float(); go = lambda t: ms(lambda: launch(f, x, p, sh, c, fwd, t)); rec["now"] = go(None); rec["now_scratch"] = scratch(); L = [t for b in BMS[per] for t in tiles(f, b)]
                for j, t in enumerate(L):
                    if (f, fwd, t) in DEAD: continue
                    if os.environ.get("TRACE"): print("TRY", name(f), case, fwd, per, t, flush = True)
                    try:
                        y = launch(f, x, p, sh, c, fwd, t)
                        if (f, fwd, t) not in SCR: SCR[f, fwd, t] = scratch()
                        if SCR[f, fwd, t]: DEAD.add((f, fwd, t)); rec["scratch"] = rec.get("scratch", 0) + 1; torch.cuda.synchronize(); continue
                        y = y.float(); e = float((y - ref).norm() / ref.norm()); k = "_".join(map(str, t)); rec[k] = go(t)
                        if not e < 0.01: bad[k] = round(e, 4)
                    except Exception as z: rec["failed"] = rec.get("failed", 0) + 1; DEAD.add((f, fwd, t))
                rec["now_again"] = go(None)
                if f[0] == "gguf" and per >= 64:
                    o._GROUPED_MAX_ROWS_ENV = "0"
                    try: rec["window"] = go(None)
                    finally: o._GROUPED_MAX_ROWS_ENV = None
                best = sorted((v, k) for k, v in rec.items() if k[0].isdigit() and k not in bad)[:4]
                out.append(dict(type = name(f), case = case, dir = "fwd" if fwd else "bwd", rows = per, ms = rec, bad = bad)); print("SW", name(f), case, "fwd" if fwd else "bwd", per, "now", rec["now"], rec["now_again"], "window", rec.get("window"), "best", best, f"x{rec['now'] / best[0][0]:.2f}" if best else "", "failed", rec.get("failed", 0), "scratch", rec.get("scratch", 0), "now has", rec["now_scratch"], "BAD " + str(len(bad)) + " " + str(dict(list(bad.items())[:3])) if bad else "", flush = True)
                del x, c, ref
        del p; torch.cuda.empty_cache()
    json.dump(out, open(OUT, "w")); print("TYPE DONE", name(f), round(time.time() - t1), "s, total", round(time.time() - T0), flush = True)
print("SWEEP DONE", round(time.time() - T0), "s", flush = True)
