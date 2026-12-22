"""
q4_linear: y = x @ W.T with a 4-bit, group-scaled W (4096 x 4096).

Design
  1. A Triton kernel expands the 4-bit weights once into a temporary fp16 matrix.
     Unpacking inside the matmul would repeat it for every row block of x and
     become ALU bound. Nothing derived from the weights is cached between calls.
  2. A dense fp16 GEMM with fp32 accumulation. The first (warm-up) call times
     several Triton tile configurations, and also the cuBLAS GEMM behind
     torch.mm, on the actual GPU. The fastest one is kept for later calls.
     Set ALLOW_CUBLAS = False to use only Triton kernels.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K = 2048, 4096, 4096
GROUP = 32
ALLOW_CUBLAS = True


@triton.jit
def _dequant_kernel(
    q_ptr, s_ptr, w_ptr,
    K: tl.constexpr, GROUP: tl.constexpr,
    ROWS: tl.constexpr, GROUPS: tl.constexpr,
):
    HALF: tl.constexpr = GROUP // 2
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    grp = tl.program_id(1) * GROUPS + tl.arange(0, GROUPS)
    byte = tl.arange(0, HALF)
    col = tl.arange(0, GROUP)

    q = tl.load(
        q_ptr
        + row[:, None, None] * (K // 2)
        + grp[None, :, None] * HALF
        + byte[None, None, :]
    ).to(tl.int32)
    s = tl.load(s_ptr + row[:, None] * (K // GROUP) + grp[None, :])[:, :, None]

    lo = ((q & 15) - 8).to(tl.float16) * s
    hi = (((q >> 4) & 15) - 8).to(tl.float16) * s
    w = tl.interleave(lo, hi)

    tl.store(
        w_ptr
        + row[:, None, None] * K
        + grp[None, :, None] * GROUP
        + col[None, None, :],
        w,
    )


@triton.jit
def _gemm_kernel(
    x_ptr, w_ptr, y_ptr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = N // BN
    rm = (pid // tiles_n) * BM + tl.arange(0, BM)
    rn = (pid % tiles_n) * BN + tl.arange(0, BN)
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


# (BM, BN, BK, num_stages, num_warps). Configurations that do not fit the GPU
# (e.g. too much shared memory on Ampere) are skipped during tuning.
_CONFIGS = [
    (128, 128, 64, 4, 4),
    (128, 128, 64, 3, 8),
    (128, 128, 32, 5, 4),
    (128, 256, 64, 3, 8),
    (256, 128, 64, 3, 8),
    (128, 256, 64, 4, 8),
    (256, 128, 64, 4, 8),
    (128, 256, 32, 5, 8),
    (256, 128, 32, 5, 8),
    (128, 64, 64, 4, 4),
]


def _make_triton_gemm(bm, bn, bk, stages, warps):
    launcher = _gemm_kernel[((M // bm) * (N // bn),)]

    def run(x, w):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        launcher(
            x, w, y, N=N, K=K, BM=bm, BN=bn, BK=bk,
            num_stages=stages, num_warps=warps,
        )
        return y

    return run


def _cublas_gemm(x, w):
    return torch.mm(x, w.t())


_DEQ_ROWS, _DEQ_GROUPS = 16, 16
_dequant_launcher = _dequant_kernel[
    (N // _DEQ_ROWS, (K // GROUP) // _DEQ_GROUPS)
]


def _dequant(Wq, scale):
    w = torch.empty((N, K), dtype=torch.float16, device=Wq.device)
    _dequant_launcher(
        Wq, scale, w, K=K, GROUP=GROUP, ROWS=_DEQ_ROWS, GROUPS=_DEQ_GROUPS,
        num_warps=4,
    )
    return w


_best = {}


def _tune(x, w, rounds=5, reps=8):
    candidates = [_make_triton_gemm(*c) for c in _CONFIGS]
    if ALLOW_CUBLAS:
        candidates.append(_cublas_gemm)

    usable, last_error = [], None
    for fn in candidates:
        try:
            fn(x, w)  # compile and check that it launches
            torch.cuda.synchronize(x.device)
            usable.append(fn)
        except Exception as e:
            last_error = e
    if not usable:
        raise RuntimeError("no usable GEMM configuration") from last_error

    times = [float("inf")] * len(usable)
    for _ in range(rounds):
        for i, fn in enumerate(usable):
            fn(x, w)
            torch.cuda.synchronize(x.device)
            t0 = time.perf_counter()
            for _ in range(reps):
                fn(x, w)
            torch.cuda.synchronize(x.device)
            times[i] = min(times[i], time.perf_counter() - t0)
    return usable[times.index(min(times))]


def q4_linear(x, Wq, scale):
    w = _dequant(Wq, scale)
    gemm = _best.get(x.device)
    if gemm is None:
        gemm = _best[x.device] = _tune(x, w)
    return gemm(x, w)
