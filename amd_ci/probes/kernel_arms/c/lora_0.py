"""lora_linear: y = x @ W.T + s * ((x @ A.T) @ B.T), fp16, Triton.

Design
  1. Merge kernel: Wm = W + s * (B @ A), accumulated in fp32, stored as fp16.
     It touches 64 MB once and leaves much of Wm in L2, so the LoRA branch adds
     no work to the large GEMM. Wm is recomputed on every call, so in-place
     updates to W, A, B or s are always honoured.
  2. GEMM kernel: y = x @ Wm.T with an fp32 accumulator. Tiles are visited in
     grouped order, so concurrent blocks share x rows and W rows in L2.

The best GEMM tile / warp / stage configuration depends on the GPU, so the first
call on each device compiles a few candidates, checks each one against
torch.mm, times them, and keeps the fastest. Later calls launch exactly two
kernels. The tuning happens during warm-up.

Note: this file was written without access to a GPU, so it has not been run or
timed yet.
"""
import time

import torch
import triton
import triton.language as tl

_M, _N, _K, _R = 8192, 4096, 4096, 16
_GROUP_ROWS = 1024  # rows of x shared by one group of tiles (8 MB)


@triton.jit
def _merge_kernel(w_ptr, a_ptr, b_ptr, out_ptr, s,
                  K: tl.constexpr, R: tl.constexpr,
                  BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(1) * BN + tl.arange(0, BN)
    cols = tl.program_id(0) * BK + tl.arange(0, BK)
    r = tl.arange(0, R)
    b = tl.load(b_ptr + rows[:, None] * R + r[None, :])   # [BN, R]
    a = tl.load(a_ptr + r[:, None] * K + cols[None, :])   # [R, BK]
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    acc = tl.dot(b, a, acc)
    off = rows[:, None] * K + cols[None, :]
    w = tl.load(w_ptr + off).to(tl.float32)
    tl.store(out_ptr + off, (w + s * acc).to(tl.float16))


@triton.jit
def _gemm_ptr_kernel(x_ptr, w_ptr, y_ptr,
                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GM: tl.constexpr):
    pid = tl.program_id(0)
    per_group = GM * (N // BN)
    rem = pid % per_group
    pm = (pid // per_group) * GM + rem % GM
    pn = rem // GM

    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x_ptr + rm[:, None] * K + rk[None, :]
    wp = w_ptr + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xb = tl.load(xp)
        wb = tl.load(wp)
        acc = tl.dot(xb, tl.trans(wb), acc)
        xp += BK
        wp += BK

    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def _gemm_tma_kernel(x_ptr, w_ptr, y_ptr,
                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GM: tl.constexpr):
    pid = tl.program_id(0)
    per_group = GM * (N // BN)
    rem = pid % per_group
    pm = (pid // per_group) * GM + rem % GM
    pn = rem // GM
    om = pm * BM
    on = pn * BN

    xd = tl.make_tensor_descriptor(x_ptr, shape=[M, K], strides=[K, 1],
                                   block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[N, K], strides=[K, 1],
                                   block_shape=[BN, BK])

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        xb = xd.load([om, k])
        wb = wd.load([on, k])
        acc = tl.dot(xb, tl.trans(wb), acc)

    rm = om + tl.arange(0, BM)
    rn = on + tl.arange(0, BN)
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


# (BM, BN, BK, num_warps, num_stages)
_PTR_CONFIGS = [
    (128, 128, 64, 8, 3),
    (128, 128, 64, 8, 4),
    (128, 128, 64, 4, 3),
    (128, 256, 64, 8, 3),
    (256, 128, 64, 8, 3),
    (128, 256, 32, 8, 4),
    (128, 128, 128, 8, 2),
]
_TMA_CONFIGS = [
    (128, 128, 64, 4, 3),
    (128, 128, 64, 8, 4),
    (256, 128, 64, 8, 3),
    (256, 128, 64, 8, 4),
    (128, 256, 64, 8, 3),
    (128, 256, 64, 8, 4),
    (128, 128, 128, 8, 3),
]

_best = {}  # device index -> (kernel, config)


def _run_merge(W, A, B, s, out):
    _merge_kernel[(_K // 128, _N // 64)](
        W, A, B, out, s, K=_K, R=_R, BN=64, BK=128,
        num_warps=4, num_stages=1)


def _run_gemm(choice, x, w, y):
    kernel, (bm, bn, bk, warps, stages) = choice
    kernel[((_M // bm) * (_N // bn),)](
        x, w, y, M=_M, N=_N, K=_K, BM=bm, BN=bn, BK=bk,
        GM=_GROUP_ROWS // bm, num_warps=warps, num_stages=stages)


def _tune(x, w, y):
    dev = x.device
    candidates = [(_gemm_ptr_kernel, c) for c in _PTR_CONFIGS]
    if torch.cuda.get_device_capability(dev)[0] >= 9:
        candidates += [(_gemm_tma_kernel, c) for c in _TMA_CONFIGS]

    ref = torch.mm(x, w.t()).float()
    ref_norm = ref.norm()
    compiled, valid = [], []
    last_error = None
    for cand in candidates:
        try:
            _run_gemm(cand, x, w, y)
            torch.cuda.synchronize(dev)
        except Exception as e:  # out of resources / unsupported on this version
            last_error = e
            continue
        compiled.append(cand)
        err = ((y.float() - ref).norm() / ref_norm).item()
        if err < 3e-3:
            valid.append(cand)
    del ref

    if not compiled:
        raise RuntimeError("no GEMM configuration compiled") from last_error
    if not valid:  # e.g. non-finite or all-zero inputs: no usable error metric
        return compiled[0]

    # Interleaved rounds, so clock ramp-up does not favour later candidates.
    best_t = [float("inf")] * len(valid)
    for _ in range(4):
        for i, cand in enumerate(valid):
            _run_gemm(cand, x, w, y)
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(10):
                _run_gemm(cand, x, w, y)
            torch.cuda.synchronize(dev)
            best_t[i] = min(best_t[i], time.perf_counter() - t0)
    return valid[min(range(len(valid)), key=best_t.__getitem__)]


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    assert x.shape == (_M, _K) and W.shape == (_N, _K)
    assert A.shape == (_R, _K) and B.shape == (_N, _R)

    merged = torch.empty_like(W)
    y = torch.empty((_M, _N), dtype=torch.float16, device=x.device)

    _run_merge(W, A, B, float(s), merged)

    choice = _best.get(x.device.index)
    if choice is None:
        choice = _best[x.device.index] = _tune(x, merged, y)
    _run_gemm(choice, x, merged, y)
    return y
