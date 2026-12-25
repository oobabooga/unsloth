"""micro.py BACKEND OUT [part]: FLUX.3 klein's layer sizes on this card: what each piece of an adapter sum costs, and variants of it. ms, median of 5 timed groups."""
import json, os, sys, time, statistics as st
be, out = sys.argv[1], sys.argv[2]; sys.path.insert(0, be); os.chdir(be)
import torch, triton, triton.language as tl
from core.inference import diffusion_native_w8a8_rdna as rdna
R = {"torch": torch.__version__, "triton": triton.__version__, "gpu": torch.cuda.get_device_name(0), "ms": {}, "block": {}, "err": {}, "fail": {}}
def save(): open(out, "w").write(json.dumps(R, indent = 1))
D = torch.device("cuda", 0); BF = torch.bfloat16; M, RK, S = int(os.environ.get("M", "4176")), 32, 0.8
torch.set_grad_enabled(False); g = torch.Generator(device = "cuda").manual_seed(0)
print("prepare", rdna.prepare(D), rdna.state(), flush = True)


@triton.jit
def lora_h(x_ptr, a_ptr, s_ptr, h_ptr, M, R, K, BLOCK_M: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0); nr = tl.cdiv(R, BLOCK_R); pm = pid // nr; pr = pid % nr
    om = pm.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M); orr = pr * BLOCK_R + tl.arange(0, BLOCK_R); ok = tl.arange(0, BLOCK_K)
    mm = om < M; mr = orr < R; rm = tl.where(mm, om, 0); rr = tl.where(mr, orr, 0)
    xp = x_ptr + rm[:, None] * K + ok[None, :]; ap = a_ptr + rr[None, :] * K + ok[:, None]; acc = tl.zeros((BLOCK_M, BLOCK_R), dtype = tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        acc = tl.dot(tl.load(xp), tl.load(ap), acc, out_dtype = tl.float32); xp += BLOCK_K; ap += BLOCK_K
    acc = acc * tl.load(s_ptr + rr)[None, :]
    tl.store(h_ptr + om[:, None] * R + orr[None, :], acc.to(h_ptr.dtype.element_ty), mask = mm[:, None] & mr[None, :])


@triton.jit
def mm_lora(a_ptr, w_ptr, xs_ptr, ws_ptr, h_ptr, b_ptr, c_ptr, M, N, K, R, HS, ROUND: tl.constexpr, SEED: tl.constexpr, ZT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr, GROUP_M: tl.constexpr):
    pid = tl.program_id(0); npm = tl.cdiv(M, BLOCK_M); npn = tl.cdiv(N, BLOCK_N); npg = GROUP_M * npn; gid = pid // npg; fm = gid * GROUP_M; gs = tl.minimum(npm - fm, GROUP_M)
    pm = fm + ((pid % npg) % gs); pn = (pid % npg) // gs
    om = pm.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M); on = pn.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
    if ZT: rm = tl.where(om < M, om, 0); rn = tl.where(on < N, on, 0)
    else: rm = tl.max_contiguous(tl.multiple_of(om % M, BLOCK_M), BLOCK_M); rn = tl.max_contiguous(tl.multiple_of(on % N, BLOCK_N), BLOCK_N)
    ok = tl.arange(0, BLOCK_K); orr = tl.arange(0, BLOCK_R)
    ap = a_ptr + rm[:, None] * K + ok[None, :]; wp = w_ptr + rn[None, :] * K + ok[:, None]; acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.int32)
    for k in range(0, tl.cdiv(K, BLOCK_K)):
        acc = tl.dot(tl.load(ap), tl.load(wp), acc, out_dtype = tl.int32); ap += BLOCK_K; wp += BLOCK_K
    y = acc.to(tl.float32) * tl.load(xs_ptr + rm)[:, None]; y = y * tl.load(ws_ptr + rn)[None, :]
    if ROUND: y = y.to(c_ptr.dtype.element_ty).to(tl.float32)
    d = y if SEED else tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
    hp = h_ptr + rm[:, None] * HS + orr[None, :]; bp = b_ptr + rn[None, :] * R + orr[:, None]
    for r in range(0, tl.cdiv(R, BLOCK_R)):
        mr = orr < R - r * BLOCK_R
        d = tl.dot(tl.load(hp, mask = mr[None, :], other = 0.0), tl.load(bp, mask = mr[:, None], other = 0.0), d, out_dtype = tl.float32); hp += BLOCK_R; bp += BLOCK_R
    y = d if SEED else y + d
    tl.store(c_ptr + om[:, None] * N + on[None, :], y.to(c_ptr.dtype.element_ty), mask = (om[:, None] < M) & (on[None, :] < N))


@triton.jit
def add_lora(y_ptr, h_ptr, b_ptr, c_ptr, M, N, R, HS, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_R: tl.constexpr):
    pid = tl.program_id(0); npn = tl.cdiv(N, BLOCK_N); pm = pid // npn; pn = pid % npn
    om = pm.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M); on = pn.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N); mask = (om[:, None] < M) & (on[None, :] < N)
    rm = tl.where(om < M, om, 0); rn = tl.where(on < N, on, 0); orr = tl.arange(0, BLOCK_R)
    d = tl.load(y_ptr + om[:, None] * N + on[None, :], mask = mask, other = 0.0).to(tl.float32)
    hp = h_ptr + rm[:, None] * HS + orr[None, :]; bp = b_ptr + rn[None, :] * R + orr[:, None]
    for r in range(0, tl.cdiv(R, BLOCK_R)):
        mr = orr < R - r * BLOCK_R
        d = tl.dot(tl.load(hp, mask = mr[None, :], other = 0.0), tl.load(bp, mask = mr[:, None], other = 0.0), d, out_dtype = tl.float32); hp += BLOCK_R; bp += BLOCK_R
    tl.store(c_ptr + om[:, None] * N + on[None, :], d.to(c_ptr.dtype.element_ty), mask = mask)


HCFG = (64, 32, 128, 4, 2); RCFG = (32, False, False)
def k_h(x, a, s, cfg = None, dt = BF):
    bm, br, bk, w, stg = cfg or HCFG; m, k = x.shape; r = a.shape[0]; br = max(br, 16) if cfg else (128 if r >= 128 else 64 if r > 32 else 32 if r > 16 else 16); h = torch.empty((m, r), device = D, dtype = dt)
    lora_h[(triton.cdiv(m, bm) * triton.cdiv(r, br),)](x, a, s, h, m, r, k, BLOCK_M = bm, BLOCK_R = br, BLOCK_K = bk, num_warps = w, num_stages = stg); return h
def k_mm(q, xs, w, ws, h, b, tile = None, rcfg = None, dt = BF):
    m, k = q.shape; n = w.shape[0]; r = b.shape[1]; bm, bn, bk, gm, wp, stg = tile or rdna._mm_cfg(m, k, "gfx1151"); br, rnd, seed = rcfg or RCFG; o = torch.empty((m, n), device = D, dtype = dt)
    mm_lora[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](q, w, xs, ws, h, b, o, m, n, k, r, h.stride(0), ROUND = rnd, SEED = seed, ZT = rdna.zero_tail((bm, bn, bk, gm, wp, stg)), BLOCK_M = bm, BLOCK_N = bn, BLOCK_K = bk, BLOCK_R = br, GROUP_M = gm, num_warps = wp, num_stages = stg, enable_fp_fusion = False); return o
def k_add(y, h, b, cfg = (64, 128, 32, 4), inplace = True):
    m, n = y.shape; bm, bn, br, wp = cfg; o = y if inplace else torch.empty_like(y)
    add_lora[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](y, h, b, o, m, n, b.shape[1], h.stride(0), BLOCK_M = bm, BLOCK_N = bn, BLOCK_R = br, num_warps = wp, enable_fp_fusion = False); return o


def ms(name, f, n = 12, reps = 5):
    try:
        f(); f(); torch.cuda.synchronize(); T = []
        for _ in range(reps):
            t = time.perf_counter()
            for _ in range(n): f()
            torch.cuda.synchronize(); T.append((time.perf_counter() - t) * 1e3 / n)
        R["ms"][name] = [round(st.median(T), 3), round(min(T), 3), round(max(T), 3)]; print(name, R["ms"][name], flush = True)
    except Exception as e: R["fail"][name] = repr(e)[:300]; print("FAIL", name, repr(e)[:300], flush = True)
    save()


rnd = lambda *s, sc = 1.0, dt = BF: (torch.randn(*s, device = D, generator = g) * sc).to(dt)
def layer(k, n): return dict(k = k, n = n, w = torch.randint(-127, 128, (n, k), device = D, dtype = torch.int8, generator = g), ws = torch.rand(n, device = D, generator = g) * 1e-3 + 1e-4, a = rnd(RK, k, sc = 0.02), b = rnd(n, RK, sc = 0.02))
s0 = torch.tensor(S, device = D); sv = lambda r: torch.full((r,), S, device = D)
if len(sys.argv) < 4 or "parts" in sys.argv[3]:
    c = torch.empty(300_000_000, device = D, dtype = torch.int8); d = torch.empty_like(c); ms("copy 300 MB (read+write)", lambda: d.copy_(c)); ms("fill 300 MB", lambda: c.fill_(1)); del c, d
    for k, n in ((3072, 3072), (3072, 18432), (9216, 3072)):
        L = layer(k, n); x = rnd(M, k); q, xs = rdna.rotq(x, 256); y = rdna.w8a8_mm(q, xs, L["w"], L["ws"], None, BF); A, B = L["a"], L["b"]; h = x @ A.t(); T = f"{k}->{n} "; At, Bt = A.t().contiguous(), B.t().contiguous()
        ms(T + "rotq", lambda: rdna.rotq(x, 256)); ms(T + "int8 mm", lambda: rdna.w8a8_mm(q, xs, L["w"], L["ws"], None, BF))
        ms(T + "main: x @ A.t()", lambda: x @ A.t()); ms(T + "main: h * scale", lambda: (h.float() * s0).to(BF)); ms(T + "main: addmm", lambda: torch.addmm(y, h, B.t()))
        ms(T + "h: A stored transposed", lambda: x @ At); ms(T + "B: h @ B.t() alone", lambda: h @ B.t()); ms(T + "B: h @ Bt", lambda: h @ Bt); ms(T + "B: addmm_ in place", lambda: y.addmm_(h, B.t())); ms(T + "B: addmm_ in place Bt", lambda: y.addmm_(h, Bt)); ms(T + "clone y", lambda: y.clone())
        for nm, dt in (("fp16", torch.float16), ("fp32", torch.float32)):
            xd, Ad, hd, Bd = x.to(dt), A.to(dt), h.to(dt), B.to(dt); ms(T + f"h {nm}", lambda: xd @ Ad.t()); ms(T + f"B {nm} h @ B.t()", lambda: hd @ Bd.t()); del xd, Ad, hd, Bd
        sc = sv(RK)
        for cfg in ((64, 32, 128, 4, 2), (64, 32, 64, 4, 2), (32, 32, 128, 4, 2), (128, 32, 128, 8, 2), (64, 32, 128, 4, 1), (64, 32, 128, 8, 2)): ms(T + f"kernel h {cfg}", lambda: k_h(x, A, sc, cfg))
        if k == 3072:
            A4 = torch.cat([A] * 4); s4 = sv(4 * RK); ms(T + "main: 4x x @ A.t()", lambda: [x @ A.t() for _ in range(4)]); ms(T + "x @ 4 stacked", lambda: x @ A4.t()); ms(T + "cat 4 A", lambda: torch.cat([A] * 4))
            for cfg in ((64, 128, 128, 4, 2), (64, 64, 128, 4, 2), (128, 128, 128, 8, 2), (32, 128, 128, 4, 2), (64, 128, 64, 4, 2)): ms(T + f"kernel h stacked {cfg}", lambda: k_h(x, A4, s4, cfg))
        for cfg in ((64, 128, 32, 4), (64, 64, 32, 4), (128, 128, 32, 8), (64, 128, 16, 4)): ms(T + f"kernel add {cfg}", lambda: k_add(y, h, B, cfg))
        base = rdna._mm_cfg(M, k, "gfx1151")
        for tile in (base, (64, 64, 128, 8, 4, 2), (128, 128, 128, 8, 8, 2), (64, 128, 128, 8, 4, 2), (64, 128, 128, 8, 8, 2)):
            for rc in ((32, False, False), (32, False, True), (16, False, False), (32, True, False)): ms(T + f"kernel mm+lora {tile} {rc}", lambda: k_mm(q, xs, L["w"], L["ws"], h, B, tile, rc), n = 6)
        ex = (q[:512].double() @ L["w"].t().double()) * xs[:512].double() * L["ws"].double() + (x[:512].double() @ A.t().double() @ B.t().double()) * S; rel = lambda v: float((v[:512].double() - ex).norm() / ex.norm()); hm = (h.float() * s0).to(BF); hk = k_h(x, A, sc)
        R["err"][T] = {"main": rel(torch.addmm(rdna.w8a8_mm(q, xs, L["w"], L["ws"], None, BF), hm, B.t())), "kernel add": rel(k_add(rdna.w8a8_mm(q, xs, L["w"], L["ws"], None, BF), hk, B)), "mm+lora": rel(k_mm(q, xs, L["w"], L["ws"], hk, B)), "mm+lora seed": rel(k_mm(q, xs, L["w"], L["ws"], hk, B, None, (32, False, True))), "mm+lora rounded": rel(k_mm(q, xs, L["w"], L["ws"], hk, B, None, (32, True, False)))}
        print(R["err"][T], flush = True); save(); del L, x, q, xs, y, A, B, h, At, Bt, ex, hm, hk; torch.cuda.empty_cache()


# a block as klein's single block runs it: q, k, v and the feed forward in on one input, two outputs; 12 blocks with their own weights
if len(sys.argv) < 4 or "block" in sys.argv[3]:
    B12 = [dict(p = [layer(3072, n) for n in (3072, 3072, 3072, 18432)], ao = layer(3072, 3072), mo = layer(9216, 3072)) for _ in range(12)]; x = rnd(M, 3072); x9 = rnd(M, 9216); s1, s4 = sv(RK), sv(4 * RK)
    mm = lambda q, xs, L: rdna.w8a8_mm(q, xs, L["w"], L["ws"], None, BF)
    def main_add(y, xx, L): hh = xx @ L["a"].t(); return torch.addmm(y, (hh.float() * s0).to(BF), L["b"].t())
    def inpl_add(y, xx, L): hh = xx @ L["a"].t(); return y.addmm_((hh.float() * s0).to(BF), L["b"].t())
    def kern_add(y, xx, L): return k_add(y, k_h(xx, L["a"], s1), L["b"])
    def two(f):
        def run(b):
            q, xs = rdna.rotq(x, 256); [f(mm(q, xs, L), x, L) for L in b["p"]]
            for xx, L in ((x, b["ao"]), (x9, b["mo"])): q, xs = rdna.rotq(xx, 256); f(mm(q, xs, L), xx, L)
        return run
    def fused(stack):
        def run(b):
            q, xs = rdna.rotq(x, 256); P = b["p"]
            if stack: hh = k_h(x, torch.cat([L["a"] for L in P]), s4); [k_mm(q, xs, L["w"], L["ws"], hh[:, i * RK : (i + 1) * RK], L["b"]) for i, L in enumerate(P)]
            else: [k_mm(q, xs, L["w"], L["ws"], k_h(x, L["a"], s1), L["b"]) for L in P]
            for xx, L in ((x, b["ao"]), (x9, b["mo"])): q, xs = rdna.rotq(xx, 256); k_mm(q, xs, L["w"], L["ws"], k_h(xx, L["a"], s1), L["b"])
        return run
    V = {"no lora": two(lambda y, xx, L: y), "main": two(main_add), "addmm_ in place": two(inpl_add), "kernel add": two(kern_add), "mm+lora": fused(False), "mm+lora stacked": fused(True)}; T = {k: [] for k in V}
    for r in range(6):
        for nm in (list(V) if r % 2 == 0 else list(V)[::-1]):
            torch.cuda.synchronize(); t = time.perf_counter()
            for _ in range(3): [V[nm](b) for b in B12]
            torch.cuda.synchronize(); T[nm].append((time.perf_counter() - t) * 1e3 / 36)
    R["block"] = {k: [round(st.median(v[1:]), 3), [round(z, 2) for z in v]] for k, v in T.items()}; print(json.dumps(R["block"], indent = 1), flush = True); save()
if len(sys.argv) > 3 and "more" in sys.argv[3]:
    TL = [(64, 128, 128, 8, 4, 2), (64, 64, 128, 8, 4, 2), (64, 64, 128, 4, 4, 2), (64, 64, 128, 2, 4, 2), (64, 64, 128, 8, 4, 1), (64, 64, 128, 8, 8, 2), (128, 64, 128, 4, 8, 2), (128, 64, 128, 8, 4, 2), (32, 128, 128, 8, 4, 2), (32, 64, 128, 8, 4, 2), (128, 128, 128, 8, 8, 2), (128, 128, 128, 4, 4, 2)]
    for k, n in ((3072, 3072), (3072, 18432), (9216, 3072), (3840, 3840), (3840, 10240), (10240, 3840), (3072, 9216), (3072, 27648), (12288, 3072), (4096, 4096), (4096, 12288), (12288, 4096)):
        L = layer(k, n); x = rnd(M, k); q, xs = rdna.rotq(x, 256); T = f"{k}->{n} "; hk = k_h(x, L["a"], sv(RK)); ms(T + "int8 mm, no lora", lambda: rdna.w8a8_mm(q, xs, L["w"], L["ws"], None, BF), n = 6)
        y = rdna.w8a8_mm(q, xs, L["w"], L["ws"], None, BF); ms(T + "main: x @ A.t(), scale, addmm", lambda: torch.addmm(y, ((x @ L["a"].t()).float() * s0).to(BF), L["b"].t()), n = 6); ms(T + "kernel h", lambda: k_h(x, L["a"], sv(RK)))
        for tile in TL: ms(T + f"mm+lora {tile}", lambda: k_mm(q, xs, L["w"], L["ws"], hk, L["b"], tile), n = 6)
        if n in (3072, 18432) and k == 3072:
            for r in (8, 16, 64, 128): h2, b2 = k_h(x, rnd(r, k, sc = 0.02), sv(r)), rnd(n, r, sc = 0.02); [ms(T + f"rank {r} mm+lora {tile} step {st_}", lambda: k_mm(q, xs, L["w"], L["ws"], h2, b2, tile, (st_, False, False)), n = 6) for tile in TL[:2] for st_ in ((16, 32) if r < 64 else (32, 64))]
        del L, x, q, xs, hk, y; torch.cuda.empty_cache()
if len(sys.argv) > 3 and "tune" in sys.argv[3]:
    torch.cuda.tunable.enable(True); torch.cuda.tunable.tuning_enable(True); [getattr(torch.cuda.tunable, f)(v) for f, v in (("set_max_tuning_duration", 20), ("set_max_tuning_time", 20), ("set_max_tuning_iterations", 10)) if hasattr(torch.cuda.tunable, f)]
    for k, n in ((3072, 3072), (3072, 18432), (9216, 3072)):
        x, A, B, y = rnd(M, k), rnd(RK, k), rnd(n, RK), rnd(M, n); t = time.time(); h = x @ A.t(); torch.addmm(y, h, B.t()); h @ B.t(); R["tune_s"] = {**R.get("tune_s", {}), f"{k}->{n}": round(time.time() - t, 1)}
        ms(f"tuned {k}->{n} x @ A.t()", lambda: x @ A.t()); ms(f"tuned {k}->{n} addmm", lambda: torch.addmm(y, h, B.t())); ms(f"tuned {k}->{n} h @ B.t()", lambda: h @ B.t()); R["tuned"] = json.loads(json.dumps(torch.cuda.tunable.get_results(), default = str)); save()
print("DONE", flush = True)
