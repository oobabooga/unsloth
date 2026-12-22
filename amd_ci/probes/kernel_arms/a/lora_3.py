"""lora_linear: y = x @ W.T + s * ((x @ A.T) @ B.T), written with Triton kernels.

Method:
  1. merge kernel: Wm = W + s * (B @ A), computed in fp32 and stored as fp16. This is about
     0.4% of the total FLOPs and leaves Wm warm in L2.
  2. GEMM kernel: y = x @ Wm.T, using fp16 tensor cores with fp32 accumulation.

The first call on each device compiles and times a small set of tile configurations, then
keeps the fastest. Later calls only launch the two kernels. The merged weight is recomputed
on every call, so in-place updates to W, A, B or s are always respected.
"""
import time

import torch
import triton
import triton.language as tl

M_TOTAL = 8192
N_TOTAL = 4096
K_TOTAL = 4096
RANK = 16


@triton.jit
def _merge_kernel(
    w_ptr, a_ptr, b_ptr, out_ptr, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_k: tl.constexpr = K // BK
    pid_n = pid // tiles_k
    pid_k = pid % tiles_k

    rn = pid_n * BN + tl.arange(0, BN)
    rk = pid_k * BK + tl.arange(0, BK)
    rr = tl.arange(0, R)

    b = tl.load(b_ptr + rn[:, None] * R + rr[None, :])
    a = tl.load(a_ptr + rr[:, None] * K + rk[None, :])
    delta = tl.dot(b, a)

    offs = rn[:, None] * K + rk[None, :]
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, (w + s * delta).to(tl.float16))


@triton.jit
def _gemm_kernel(
    x_ptr, w_ptr, y_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = N // BN
    group_size: tl.constexpr = GM * tiles_n
    group = pid // group_size
    within = pid % group_size
    pid_m = group * GM + within % GM
    pid_n = within // GM

    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)

    x_ptrs = x_ptr + rm[:, None] * K + rk[None, :]
    w_ptrs = w_ptr + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        xt = tl.load(x_ptrs + k)
        wt = tl.load(w_ptrs + k)
        acc += tl.dot(xt, tl.trans(wt))

    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def _gemm_tma_kernel(
    x_ptr, w_ptr, y_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GM: tl.constexpr,
):
    pid = tl.program_id(0)
    tiles_n: tl.constexpr = N // BN
    group_size: tl.constexpr = GM * tiles_n
    group = pid // group_size
    within = pid % group_size
    pid_m = group * GM + within % GM
    pid_n = within // GM
    m0 = pid_m * BM
    n0 = pid_n * BN

    xd = tl.make_tensor_descriptor(
        x_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK]
    )
    wd = tl.make_tensor_descriptor(
        w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BN, BK]
    )

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        xt = xd.load([m0, k])
        wt = wd.load([n0, k])
        acc += tl.dot(xt, tl.trans(wt))

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


# (BN, BK, num_warps)
_MERGE_CONFIGS = [
    (128, 128, 4),
    (64, 256, 4),
    (128, 256, 8),
]

# (BM, BN, BK, GM, num_warps, num_stages)
_GEMM_CONFIGS = [
    (128, 256, 64, 8, 8, 3),
    (128, 256, 64, 16, 8, 3),
    (128, 256, 64, 8, 8, 4),
    (256, 128, 64, 8, 8, 3),
    (256, 128, 64, 8, 8, 4),
    (128, 256, 32, 8, 8, 4),
    (128, 256, 128, 8, 8, 2),
    (128, 128, 64, 16, 4, 3),
    (128, 128, 32, 16, 4, 4),
]

_GEMM_TMA_CONFIGS = [
    (128, 256, 64, 8, 8, 3),
    (128, 256, 64, 16, 8, 3),
    (128, 256, 64, 8, 8, 4),
    (256, 128, 64, 8, 8, 3),
    (256, 128, 64, 8, 8, 4),
    (128, 256, 128, 8, 8, 2),
    (128, 256, 128, 8, 8, 3),
    (128, 128, 64, 16, 4, 3),
]


def _run_merge(cfg, W, A, B, s, out):
    bn, bk, warps = cfg
    grid = ((N_TOTAL // bn) * (K_TOTAL // bk),)
    _merge_kernel[grid](
        W, A, B, out, s,
        N=N_TOTAL, K=K_TOTAL, R=RANK, BN=bn, BK=bk,
        num_warps=warps,
    )


def _run_gemm(choice, x, W, y):
    kernel, (bm, bn, bk, gm, warps, stages) = choice
    grid = ((M_TOTAL // bm) * (N_TOTAL // bn),)
    kernel[grid](
        x, W, y,
        M=M_TOTAL, N=N_TOTAL, K=K_TOTAL,
        BM=bm, BN=bn, BK=bk, GM=gm,
        num_warps=warps, num_stages=stages,
    )


def _time(fn, repeats, inner):
    best = float("inf")
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / inner)
    return best


def _pick(candidates, run):
    """Return the fastest candidate; ones that fail to compile or fit are skipped."""
    timed = []
    last_err = None
    for c in candidates:
        try:
            run(c)  # compile
            timed.append((_time(lambda: run(c), 3, 4), c))
        except Exception as e:  # out of resources / API missing in this Triton version
            last_err = e
    if not timed:
        raise RuntimeError("no kernel configuration could be launched") from last_err
    timed.sort(key=lambda t: t[0])
    finalists = [c for _, c in timed[:4]]
    best = {i: float("inf") for i in range(len(finalists))}
    for _ in range(3):  # interleaved, so clock drift affects all finalists alike
        for i, c in enumerate(finalists):
            best[i] = min(best[i], _time(lambda: run(c), 3, 5))
    return finalists[min(best, key=best.get)]


_CHOICE = {}


def _tune(x, W, A, B, s, Wm, y):
    merge_cfg = _pick(_MERGE_CONFIGS, lambda c: _run_merge(c, W, A, B, s, Wm))
    _run_merge(merge_cfg, W, A, B, s, Wm)

    candidates = [(_gemm_kernel, c) for c in _GEMM_CONFIGS]
    if torch.cuda.get_device_capability(x.device)[0] >= 9:
        candidates += [(_gemm_tma_kernel, c) for c in _GEMM_TMA_CONFIGS]
    gemm_choice = _pick(candidates, lambda c: _run_gemm(c, x, Wm, y))
    return merge_cfg, gemm_choice


def lora_linear(x, W, A, B, s):
    s = float(s)
    dev = x.device
    Wm = torch.empty((N_TOTAL, K_TOTAL), dtype=torch.float16, device=dev)
    y = torch.empty((M_TOTAL, N_TOTAL), dtype=torch.float16, device=dev)

    choice = _CHOICE.get(dev)
    if choice is None:
        assert tuple(x.shape) == (M_TOTAL, K_TOTAL)
        assert tuple(W.shape) == (N_TOTAL, K_TOTAL)
        assert tuple(A.shape) == (RANK, K_TOTAL)
        assert tuple(B.shape) == (N_TOTAL, RANK)
        with torch.cuda.device(dev):
            choice = _tune(x, W, A, B, s, Wm, y)
        _CHOICE[dev] = choice

    merge_cfg, gemm_choice = choice
    _run_merge(merge_cfg, W, A, B, s, Wm)
    _run_gemm(gemm_choice, x, Wm, y)
    return y
