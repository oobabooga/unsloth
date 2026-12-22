"""q4_linear: y = x @ W.T with W stored as 4-bit values and per-32-column scales.

Two designs are implemented:
  * two-step: a Triton kernel expands W to float16 once, then a float16 matmul
    (cuBLAS or a Triton tensor-core kernel) runs on it;
  * fused: a Triton matmul that expands the 4-bit weights inside the K loop, which
    moves 4x fewer weight bytes but repeats the expansion for each row tile.
Which one wins depends on the GPU (SM count, L2 bandwidth), so the first call
(warm-up) times all variants on the real inputs and keeps the fastest accurate one.
W is expanded again on every call; nothing derived from the inputs is cached.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K = 2048, 4096, 4096


@triton.jit
def _dequant_kernel(q_ptr, s_ptr, w_ptr, K: tl.constexpr, R: tl.constexpr, G: tl.constexpr):
    # One program expands R rows x G groups (a group = 16 bytes = 32 columns).
    row = tl.program_id(0) * R + tl.arange(0, R)
    grp = tl.program_id(1) * G + tl.arange(0, G)
    byt = tl.arange(0, 16)
    col = tl.arange(0, 32)

    q = tl.load(q_ptr + row[:, None, None] * (K // 2) + grp[None, :, None] * 16 + byt[None, None, :])
    s = tl.load(s_ptr + row[:, None] * (K // 32) + grp[None, :]).to(tl.float32)[:, :, None]
    lo = (((q & 15).to(tl.float32) - 8.0) * s).to(tl.float16)
    hi = ((((q >> 4) & 15).to(tl.float32) - 8.0) * s).to(tl.float16)
    w = tl.interleave(lo, hi)  # [R, G, 32]
    tl.store(w_ptr + row[:, None, None] * K + grp[None, :, None] * 32 + col[None, None, :], w)


@triton.jit
def _matmul_kernel(x_ptr, w_ptr, y_ptr, N: tl.constexpr, K: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x_ptr + rm[:, None] * K + rk[None, :]
    wp = w_ptr + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(xp)
        b = tl.load(wp)
        acc = tl.dot(a, tl.trans(b), acc)
        xp += BK
        wp += BK
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def _fused_kernel(x_ptr, q_ptr, s_ptr, y_ptr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rg = tl.arange(0, BK // 32)
    rb = tl.arange(0, 16)
    xp = x_ptr + rm[:, None] * K + rk[None, :]
    qp = q_ptr + rn[:, None, None] * (K // 2) + rg[None, :, None] * 16 + rb[None, None, :]
    sp = s_ptr + rn[:, None] * (K // 32) + rg[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(xp)
        q = tl.load(qp)
        s = tl.load(sp).to(tl.float32)[:, :, None]
        lo = (((q & 15).to(tl.float32) - 8.0) * s).to(tl.float16)
        hi = ((((q >> 4) & 15).to(tl.float32) - 8.0) * s).to(tl.float16)
        b = tl.interleave(lo, hi).reshape(BN, BK)
        acc = tl.dot(a, tl.trans(b), acc)
        xp += BK
        qp += BK // 2
        sp += BK // 32
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


def _dequant(Wq, scale):
    w = torch.empty((N, K), dtype=torch.float16, device=Wq.device)
    R, G = 16, 8
    _dequant_kernel[(N // R, K // (32 * G))](Wq, scale, w, K, R, G, num_warps=4)
    return w


def _run_blas(x, Wq, scale):
    w = _dequant(Wq, scale)
    return torch.mm(x, w.t())


def _make_two_step(BM, BN, BK, warps, stages):
    grid = (M // BM, N // BN)

    def run(x, Wq, scale):
        w = _dequant(Wq, scale)
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _matmul_kernel[grid](x, w, y, N, K, BM, BN, BK, num_warps=warps, num_stages=stages)
        return y

    return run


def _make_fused(BM, BN, BK, warps, stages):
    grid = (M // BM, N // BN)

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _fused_kernel[grid](x, Wq, scale, y, N, K, BM, BN, BK, num_warps=warps, num_stages=stages)
        return y

    return run


_TILES = [
    (128, 256, 64, 8, 3),
    (256, 128, 64, 8, 3),
    (128, 128, 64, 8, 3),
]
_CANDIDATES = (
    [_run_blas]
    + [_make_two_step(*t) for t in _TILES]
    + [_make_fused(*t) for t in _TILES]
)
_best = {}


def _measure(fn, args, rounds=5, reps=8):
    for _ in range(3):
        fn(*args)
    best = float("inf")
    for _ in range(rounds):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            fn(*args)
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / reps)
    return best


def _select(x, Wq, scale):
    args = (x, Wq, scale)
    ref = _run_blas(*args).float()
    ref_norm = ref.norm()
    best_fn, best_t = _run_blas, _measure(_run_blas, args)
    for fn in _CANDIDATES[1:]:
        try:
            err = (fn(*args).float() - ref).norm()
            if not bool(err <= 2e-3 * ref_norm):
                continue
            t = _measure(fn, args)
        except Exception:
            continue
        if t < best_t:
            best_fn, best_t = fn, t
    return best_fn


@torch.no_grad()
def q4_linear(x, Wq, scale):
    fn = _best.get(x.device)
    if fn is None:
        with torch.cuda.device(x.device):
            fn = _select(x, Wq, scale)
        _best[x.device] = fn
    return fn(x, Wq, scale)
