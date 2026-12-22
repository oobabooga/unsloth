"""q4_linear: y = x @ W.T with 4-bit W (one fp16 scale per 32 columns), fp16 in / fp16 out.

Two designs are implemented:
  * two-stage: unpack W once to a fp16 scratch (every call), then a dense fp16 matmul
    (Triton kernel, or cuBLAS through torch.matmul);
  * fused: unpack each W tile inside the matmul kernel, with no scratch.
The best design and tile size depend on the GPU (SM count, L2, tensor core generation), so the
first call on each device times all candidates on the real inputs, drops any that fail to compile
or disagree with the cuBLAS result, and keeps the fastest. Later calls go straight to the winner.
The unpacked W is never reused between calls.

This file was written without access to a GPU: it has not been run or timed by its author.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K = 2048, 4096, 4096
GROUP = 32


@triton.jit
def _dequant_kernel(wq_ptr, s_ptr, w_ptr, R: tl.constexpr):
    # Everything is contiguous, so W is a flat list of groups:
    # group g = 16 bytes at 16*g, one scale at g, 32 outputs at 32*g.
    g = tl.program_id(0) * R + tl.arange(0, R)
    q = tl.load(wq_ptr + g[:, None] * 16 + tl.arange(0, 16)[None, :])
    s = tl.load(s_ptr + g)[:, None]
    lo = ((q & 15).to(tl.int16) - 8).to(tl.float16) * s
    hi = ((q >> 4).to(tl.int16) - 8).to(tl.float16) * s
    w = tl.reshape(tl.join(lo, hi), (R, 32))
    tl.store(w_ptr + g[:, None] * 32 + tl.arange(0, 32)[None, :], w)


@triton.jit
def _matmul_kernel(
    x_ptr, w_ptr, y_ptr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x_ptr + rm[:, None] * K + rk[None, :]
    wp = w_ptr + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        a = tl.load(xp)
        b = tl.load(wp)
        acc = tl.dot(a, tl.trans(b), acc)
        xp += BK
        wp += BK
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def _fused_kernel(
    x_ptr, wq_ptr, s_ptr, y_ptr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HK: tl.constexpr, GK: tl.constexpr,  # BK // 2 bytes, BK // 32 scales
):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    xp = x_ptr + rm[:, None] * K + tl.arange(0, BK)[None, :]
    qp = wq_ptr + rn[:, None] * (K // 2) + tl.arange(0, HK)[None, :]
    sp = s_ptr + rn[:, None] * (K // 32) + tl.arange(0, GK)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        a = tl.load(xp)
        q = tl.load(qp)
        s = tl.load(sp)
        lo = ((q & 15).to(tl.int16) - 8).to(tl.float16)
        hi = ((q >> 4).to(tl.int16) - 8).to(tl.float16)
        b = tl.reshape(tl.join(lo, hi), (BN, BK))
        sb = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, GK, 32)), (BN, BK))
        b = b * sb
        acc = tl.dot(a, tl.trans(b), acc)
        xp += BK
        qp += HK
        sp += GK
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


_DEQ_R = 128
_DEQ_GRID = (N * K // GROUP // _DEQ_R,)


def _dequant(Wq, scale):
    W = torch.empty((N, K), dtype=torch.float16, device=Wq.device)
    _dequant_kernel[_DEQ_GRID](Wq, scale, W, R=_DEQ_R, num_warps=4)
    return W


def _run_blas(x, Wq, scale):
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    W = _dequant(Wq, scale)
    torch.matmul(x, W.t(), out=y)
    return y


def _make_two_stage(bm, bn, bk, warps, stages):
    grid = (M // bm, N // bn)

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        W = _dequant(Wq, scale)
        _matmul_kernel[grid](
            x, W, y, N=N, K=K, BM=bm, BN=bn, BK=bk,
            num_warps=warps, num_stages=stages,
        )
        return y

    return run


def _make_fused(bm, bn, bk, warps, stages):
    grid = (M // bm, N // bn)

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _fused_kernel[grid](
            x, Wq, scale, y, N=N, K=K, BM=bm, BN=bn, BK=bk,
            HK=bk // 2, GK=bk // 32,
            num_warps=warps, num_stages=stages,
        )
        return y

    return run


# (BM, BN, BK, num_warps, num_stages)
_TWO_STAGE = [
    (128, 128, 64, 4, 4),
    (128, 128, 64, 8, 3),
    (128, 128, 32, 4, 4),
    (128, 128, 32, 8, 4),
    (256, 64, 32, 4, 4),
    (256, 64, 64, 8, 3),
    (256, 128, 64, 8, 3),
    (128, 256, 64, 8, 3),
    (128, 64, 64, 4, 4),
    (128, 64, 32, 4, 5),
]
_FUSED = [
    (128, 128, 64, 8, 3),
    (256, 64, 64, 8, 3),
    (256, 128, 64, 8, 3),
    (256, 64, 32, 4, 4),
]

_best = {}


def _time(fn, args, calls, rounds):
    best = float("inf")
    for _ in range(rounds):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(*args)
            torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / calls)
    return best


def _select(x, Wq, scale):
    args = (x, Wq, scale)
    ref = _run_blas(*args).float()
    tol = 2e-3 * ref.norm().item()

    candidates = [_run_blas]
    candidates += [_make_two_stage(*c) for c in _TWO_STAGE]
    candidates += [_make_fused(*c) for c in _FUSED]

    timed = []
    for fn in candidates:
        try:
            out = fn(*args)
            if fn is not _run_blas and not ((out.float() - ref).norm().item() <= tol):
                continue
            _time(fn, args, 3, 1)
            timed.append((_time(fn, args, 10, 3), fn))
        except Exception:
            # Tile does not fit this GPU or is not supported by this Triton version.
            continue
    if not timed:
        return _run_blas

    # Re-time the closest candidates for longer before deciding.
    timed.sort(key=lambda t: t[0])
    final = [(_time(fn, args, 30, 5), fn) for _, fn in timed[:4]]
    return min(final, key=lambda t: t[0])[1]


@torch.no_grad()
def q4_linear(x, Wq, scale):
    """x: fp16 [2048, 4096], Wq: uint8 [4096, 2048], scale: fp16 [4096, 128] -> fp16 [2048, 4096]"""
    fn = _best.get(x.device)
    if fn is None:
        with torch.cuda.device(x.device):
            fn = _best[x.device] = _select(x, Wq, scale)
    return fn(x, Wq, scale)
