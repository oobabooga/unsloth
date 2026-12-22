"""
lora_linear: y = x @ W.T + s * ((x @ A.T) @ B.T)

Strategy
  1. Fold the LoRA update into the weight: Wm = W + s * (B @ A). This is one
     memory-bound pass over W, cheaper than touching x or y an extra time.
     It is redone on every call, so changes to W/A/B/s are always honoured.
  2. Run one large tiled fp16 GEMM, y = x @ Wm.T, with fp32 accumulation.

The first call compiles and times a few GEMM tilings, then keeps the fastest
for that device, so warm-up must include at least one call.
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_kernel(
    W, A, B, Wm, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = pid_k * BK + tl.arange(0, BK)
    rr = tl.arange(0, R)

    b = tl.load(B + rn[:, None] * R + rr[None, :])
    a = tl.load(A + rr[:, None] * K + rk[None, :])
    delta = tl.dot(b, a)  # fp32

    off = rn[:, None] * K + rk[None, :]
    w = tl.load(W + off).to(tl.float32)
    tl.store(Wm + off, (w + s * delta).to(tl.float16))


@triton.jit
def _gemm_kernel(
    X, W, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Grouped tile order: concurrent programs share rows of X and W in L2.
    pid = tl.program_id(0)
    width = GROUP * (N // BN)
    pid_m = (pid // width) * GROUP + pid % GROUP
    pid_n = (pid % width) // GROUP

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_ptr = X + rm[:, None] * K + rk[None, :]
    w_ptr = W + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xb = tl.load(x_ptr)
        wb = tl.load(w_ptr)
        acc = tl.dot(xb, tl.trans(wb), acc)
        x_ptr += BK
        w_ptr += BK

    tl.store(Y + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


# (BM, BN, BK, GROUP, num_warps, num_stages)
_CONFIGS = [
    (128, 128, 32, 8, 4, 4),
    (128, 128, 32, 8, 8, 4),
    (128, 128, 64, 8, 4, 3),
    (128, 128, 64, 8, 8, 3),
    (128, 128, 64, 8, 8, 4),
    (128, 128, 64, 16, 8, 3),
    (128, 256, 32, 8, 8, 4),
    (128, 256, 64, 8, 8, 3),
    (128, 256, 64, 8, 8, 4),
    (256, 128, 32, 8, 8, 4),
    (256, 128, 64, 8, 8, 3),
    (256, 128, 64, 8, 8, 4),
    (256, 128, 64, 4, 8, 3),
    (64, 256, 64, 16, 4, 3),
    (64, 128, 64, 16, 4, 4),
]

_BEST = {}


def _run_gemm(x, w, y, M, N, K, cfg):
    bm, bn, bk, group, warps, stages = cfg
    _gemm_kernel[((M // bm) * (N // bn),)](
        x, w, y,
        M=M, N=N, K=K,
        BM=bm, BN=bn, BK=bk, GROUP=group,
        num_warps=warps, num_stages=stages,
    )


def _tune(x, w, y, M, N, K):
    dev = x.device
    usable = []
    last_err = None
    for cfg in _CONFIGS:
        bm, bn, bk, group, _, _ = cfg
        if M % bm or N % bn or K % bk or (M // bm) % group:
            continue
        try:
            _run_gemm(x, w, y, M, N, K, cfg)
            torch.cuda.synchronize(dev)
            usable.append(cfg)
        except Exception as e:  # e.g. too much shared memory on this GPU
            last_err = e
    if not usable:
        raise RuntimeError("no usable GEMM configuration") from last_err

    best = {cfg: float("inf") for cfg in usable}
    reps = 8
    for _ in range(3):
        for cfg in usable:
            _run_gemm(x, w, y, M, N, K, cfg)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(reps):
                _run_gemm(x, w, y, M, N, K, cfg)
            torch.cuda.synchronize(dev)
            best[cfg] = min(best[cfg], time.perf_counter() - t0)
    return min(best, key=best.get)


def lora_linear(x, W, A, B, s):
    M, K = x.shape
    N = W.shape[0]
    R = A.shape[0]

    wm = torch.empty_like(W)
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)

    _merge_kernel[(N // 128, K // 128)](
        W, A, B, wm, float(s),
        N=N, K=K, R=R, BN=128, BK=128,
        num_warps=4, num_stages=1,
    )

    key = (x.device.index, M, N, K)
    cfg = _BEST.get(key)
    if cfg is None:
        cfg = _BEST[key] = _tune(x, wm, y, M, N, K)

    _run_gemm(x, wm, y, M, N, K, cfg)
    return y
