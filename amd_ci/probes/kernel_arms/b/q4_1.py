"""q4_linear: y = x @ W.T with W stored as 4-bit values plus one scale per 32 columns.

Two designs are implemented:
  * two-step: a Triton kernel expands W to fp16 once, then an fp16 GEMM
    (Triton tiles, or cuBLAS via torch.mm) accumulates in fp32;
  * fused: 4-bit weights are expanded inside the GEMM tile, which moves less memory
    but repeats the decode for every row tile of x.
Which one wins depends on the GPU, so the first call on each device (warm-up) compiles
and times the candidates, and later calls go straight to the fastest. That makes the
first call slow. No quantized or expanded weights are cached between calls.

This file was written without access to a GPU: it has not been run or timed.
Run it directly to check accuracy and speed.
"""
import torch
import triton
import triton.language as tl

M, N, K = 2048, 4096, 4096
GROUP = 32
NG = K // GROUP


@triton.jit
def _unpack(q, s):
    # Put the nibble in the mantissa of an fp16 in [16, 32): value = 16 + nibble (exact).
    q16 = q.to(tl.int16)
    lo = (((q16 & 0x0F) << 6) | 0x4C00).to(tl.float16, bitcast=True)
    hi = (((q16 & 0xF0) << 2) | 0x4C00).to(tl.float16, bitcast=True)
    return (lo - 24.0) * s, (hi - 24.0) * s


@triton.jit
def _dequant_kernel(Wq, S, W32, NG: tl.constexpr):
    # One row per program; with 4 warps each thread owns one 16-byte group.
    row = tl.program_id(0)
    g = tl.arange(0, NG)
    b = tl.arange(0, 16)
    off = row * (NG * 16) + g[:, None] * 16 + b[None, :]
    q = tl.load(Wq + off)
    s = tl.load(S + row * NG + g)
    lo, hi = _unpack(q, s[:, None])
    lo_i = lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi_i = hi.to(tl.int16, bitcast=True).to(tl.int32) << 16
    # Two fp16 values per int32 store.
    tl.store(W32 + off, lo_i | hi_i)


@triton.jit
def _mm_kernel(X, W, Y,
               N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    on = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    xp = X + om[:, None] * K + ok[None, :]
    wp = W + ok[:, None] + on[None, :] * K
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(xp)
        b = tl.load(wp)
        acc = tl.dot(a, b, acc)
        xp += BK
        wp += BK
    tl.store(Y + om[:, None] * N + on[None, :], acc.to(tl.float16))


@triton.jit
def _fused_kernel(X, Wq, S, Y,
                  N: tl.constexpr, K: tl.constexpr, NG: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr):
    # K step is 32: exactly one scale per output column per iteration.
    om = tl.program_id(0) * BM + tl.arange(0, BM)
    on = tl.program_id(1) * BN + tl.arange(0, BN)
    ok = tl.arange(0, 32)
    ob = tl.arange(0, 16)
    xp = X + om[:, None] * K + ok[None, :]
    qp = Wq + ob[:, None] + on[None, :] * (K // 2)
    sp = S + on * NG
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, NG):
        a = tl.load(xp)
        q = tl.load(qp)
        s = tl.load(sp)
        lo, hi = _unpack(q, s[None, :])
        # [16, BN, 2] -> [16, 2, BN] -> [32, BN]; the low nibble is the even column.
        b = tl.reshape(tl.permute(tl.join(lo, hi), (0, 2, 1)), (32, BN))
        acc = tl.dot(a, b, acc)
        xp += 32
        qp += 16
        sp += 1
    tl.store(Y + om[:, None] * N + on[None, :], acc.to(tl.float16))


def _dequant(Wq, scale):
    w = torch.empty((N, K), dtype=torch.float16, device=Wq.device)
    _dequant_kernel[(N,)](Wq, scale, w.view(torch.int32), NG, num_warps=4)
    return w


def _make_two_step(BM, BN, BK, stages, warps):
    grid = (M // BM, N // BN)

    def run(x, Wq, scale):
        w = _dequant(Wq, scale)
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _mm_kernel[grid](x, w, y, N, K, BM, BN, BK,
                         num_stages=stages, num_warps=warps)
        return y

    run.label = f"two_step BM={BM} BN={BN} BK={BK} stages={stages} warps={warps}"
    return run


def _make_fused(BM, BN, stages, warps):
    grid = (M // BM, N // BN)

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _fused_kernel[grid](x, Wq, scale, y, N, K, NG, BM, BN,
                            num_stages=stages, num_warps=warps)
        return y

    run.label = f"fused BM={BM} BN={BN} stages={stages} warps={warps}"
    return run


def _two_step_blas(x, Wq, scale):
    w = _dequant(Wq, scale)
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    torch.mm(x, w.t(), out=y)
    return y


_two_step_blas.label = "two_step cuBLAS"

_CANDIDATES = [
    _two_step_blas,
    _make_two_step(128, 128, 64, 4, 4),
    _make_two_step(128, 128, 64, 4, 8),
    _make_two_step(128, 128, 32, 5, 4),
    _make_two_step(256, 128, 64, 3, 8),
    _make_two_step(256, 128, 32, 4, 8),
    _make_two_step(128, 256, 64, 3, 8),
    _make_two_step(64, 128, 64, 4, 4),
    _make_two_step(128, 64, 64, 4, 4),
    _make_fused(128, 128, 5, 8),
    _make_fused(256, 128, 4, 8),
    _make_fused(128, 256, 4, 8),
]

_BEST = {}


def _time_ms(fn, args, reps):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(reps):
        fn(*args)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / reps


def _tune(args):
    alive, last_error = [], None
    for fn in _CANDIDATES:
        try:
            fn(*args)  # compile and warm up
            fn(*args)
            torch.cuda.synchronize()
            alive.append(fn)
        except Exception as e:  # e.g. the config does not fit this GPU's shared memory
            last_error = e
    if not alive:
        raise RuntimeError("no q4_linear variant could run") from last_error
    best = {fn: float("inf") for fn in alive}
    for _ in range(5):  # interleaved rounds, so clock drift hits all variants alike
        for fn in alive:
            best[fn] = min(best[fn], _time_ms(fn, args, 8))
    # Re-time the leaders for longer before choosing.
    top = sorted(alive, key=best.get)[:3]
    final = {fn: float("inf") for fn in top}
    for _ in range(8):
        for fn in top:
            final[fn] = min(final[fn], _time_ms(fn, args, 20))
    return min(top, key=final.get)


@torch.no_grad()
def q4_linear(x, Wq, scale):
    fn = _BEST.get(x.device)
    if fn is None:
        assert x.shape == (M, K) and x.dtype == torch.float16
        assert Wq.shape == (N, K // 2) and Wq.dtype == torch.uint8
        assert scale.shape == (N, NG) and scale.dtype == torch.float16
        with torch.cuda.device(x.device):
            fn = _tune((x, Wq, scale))
        _BEST[x.device] = fn
    return fn(x, Wq, scale)


def _reference(x, Wq, scale):
    nib = torch.stack((Wq & 15, Wq >> 4), dim=-1).reshape(N, K).float()
    W = (nib - 8.0) * scale.float().repeat_interleave(GROUP, dim=1)
    return x.float() @ W.t()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    Wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    scale = (torch.rand(N, NG, device="cuda") * 0.01 + 0.002).half()
    args = (x, Wq, scale)
    ref = _reference(*args)
    q4_linear(*args)
    for fn in _CANDIDATES:
        try:
            y = fn(*args)
            err = ((y.float() - ref).norm() / ref.norm()).item()
            ms = min(_time_ms(fn, args, 20) for _ in range(5))
            print(f"{fn.label:55s} rel_l2={err:.2e}  {ms:.4f} ms")
        except Exception as e:
            print(f"{fn.label:55s} failed: {type(e).__name__}")
    print("selected:", _BEST[x.device].label)
