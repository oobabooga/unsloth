import time

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:  # older Triton: pointer kernels are used instead
    TensorDescriptor = None

# y = x @ W^T + s * (x @ A^T) @ B^T  ==  x @ (W + s * B @ A)^T
# 1) fold the rank-16 update into a temporary fp16 copy of W (a single cheap pass)
# 2) run one large fp16 GEMM with fp32 accumulation
# The fold is redone on every call, so in-place updates of W/A/B/s are always seen.
# The first call on a device times a few tile shapes and keeps the fastest.


@triton.jit
def _merge_kernel(w_ptr, a_ptr, b_ptr, o_ptr, s,
                  N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                  BN: tl.constexpr, BK: tl.constexpr, USE_DOT: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)

    if USE_DOT:
        offs_r = tl.arange(0, R)
        b = tl.load(b_ptr + offs_n[:, None] * R + offs_r[None, :])
        a = tl.load(a_ptr + offs_r[:, None] * K + offs_k[None, :])
        acc = tl.dot(b, a)
    else:
        acc = tl.zeros((BN, BK), dtype=tl.float32)
        for r in tl.static_range(R):
            bc = tl.load(b_ptr + offs_n * R + r).to(tl.float32)
            ar = tl.load(a_ptr + r * K + offs_k).to(tl.float32)
            acc += bc[:, None] * ar[None, :]

    offs = offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(o_ptr + offs, (w + s * acc).to(tl.float16))


@triton.jit
def _gemm_ptr_kernel(x_ptr, w_ptr, y_ptr,
                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GROUP: tl.constexpr):
    pid = tl.program_id(0)
    NPN: tl.constexpr = N // BN
    WIDTH: tl.constexpr = GROUP * NPN
    STEPS: tl.constexpr = K // BK
    gid = pid // WIDTH
    rem = pid % WIDTH
    pid_m = gid * GROUP + rem % GROUP
    pid_n = rem // GROUP

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)

    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_k[:, None] + offs_n[None, :] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, STEPS):
        xt = tl.load(x_ptrs)
        wt = tl.load(w_ptrs)
        acc = tl.dot(xt, wt, acc)
        x_ptrs += BK
        w_ptrs += BK

    tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def _gemm_tma_kernel(x_desc, w_desc, y_desc,
                     N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GROUP: tl.constexpr):
    pid = tl.program_id(0)
    NPN: tl.constexpr = N // BN
    WIDTH: tl.constexpr = GROUP * NPN
    STEPS: tl.constexpr = K // BK
    gid = pid // WIDTH
    rem = pid % WIDTH
    pid_m = gid * GROUP + rem % GROUP
    pid_n = rem // GROUP
    m0 = pid_m * BM
    n0 = pid_n * BN

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, STEPS):
        xt = x_desc.load([m0, k * BK])
        wt = w_desc.load([n0, k * BK])
        acc = tl.dot(xt, wt.T, acc)

    y_desc.store([m0, n0], acc.to(tl.float16))


# (BN, BK, USE_DOT, num_warps)
_MERGE_CFGS = [
    (128, 128, True, 4),
    (64, 128, True, 4),
    (64, 128, False, 4),
    (32, 256, False, 4),
]

# (BM, BN, BK, GROUP, num_stages, num_warps)
_PTR_CFGS = [
    (128, 256, 64, 8, 3, 8),
    (128, 256, 32, 8, 4, 8),
    (256, 128, 64, 4, 3, 8),
    (256, 128, 32, 4, 4, 8),
    (128, 128, 64, 8, 3, 4),
    (128, 128, 32, 8, 4, 4),
    (128, 128, 64, 8, 4, 8),
    (128, 64, 64, 8, 4, 4),
]
_HOPPER_CFGS = [
    (128, 256, 64, 8, 4, 8),
    (128, 256, 64, 8, 3, 8),
    (256, 128, 64, 4, 4, 8),
    (256, 128, 64, 4, 3, 8),
    (128, 256, 128, 8, 3, 8),
    (256, 128, 128, 4, 3, 8),
    (128, 128, 64, 8, 4, 4),
]
_BLACKWELL_CFGS = [
    (256, 256, 64, 4, 3, 8),
    (256, 256, 64, 4, 4, 8),
    (256, 256, 128, 4, 2, 8),
    (128, 256, 64, 8, 4, 8),
    (128, 256, 128, 8, 3, 8),
    (256, 128, 64, 4, 4, 8),
    (256, 128, 128, 4, 3, 8),
    (128, 128, 64, 8, 4, 4),
]


def _run_merge(cfg, W, A, B, out, s):
    bn, bk, use_dot, warps = cfg
    N, K = W.shape
    _merge_kernel[(N // bn, K // bk)](
        W, A, B, out, s,
        N=N, K=K, R=A.shape[0], BN=bn, BK=bk, USE_DOT=use_dot,
        num_warps=warps,
    )


def _run_gemm(kind, cfg, x, W, y):
    bm, bn, bk, group, stages, warps = cfg
    M, K = x.shape
    N = W.shape[0]
    grid = ((M // bm) * (N // bn),)
    if kind == "tma":
        _gemm_tma_kernel[grid](
            TensorDescriptor(x, [M, K], [K, 1], [bm, bk]),
            TensorDescriptor(W, [N, K], [K, 1], [bn, bk]),
            TensorDescriptor(y, [M, N], [N, 1], [bm, bn]),
            N=N, K=K, BM=bm, BN=bn, BK=bk, GROUP=group,
            num_stages=stages, num_warps=warps,
        )
    else:
        _gemm_ptr_kernel[grid](
            x, W, y,
            M=M, N=N, K=K, BM=bm, BN=bn, BK=bk, GROUP=group,
            num_stages=stages, num_warps=warps,
        )


def _time(fn, inner, rounds=6):
    fn()  # compile
    fn()
    torch.cuda.synchronize()
    best = float("inf")
    for _ in range(rounds):
        t0 = time.perf_counter()
        for _ in range(inner):
            fn()
        torch.cuda.synchronize()
        best = min(best, (time.perf_counter() - t0) / inner)
    return best


def _pick(cands, make_fn, inner):
    best, best_t, err = None, float("inf"), None
    for c in cands:
        try:
            t = _time(make_fn(c), inner)
        except Exception as e:  # does not fit / unsupported on this GPU
            err = e
            continue
        if t < best_t:
            best, best_t = c, t
    return best, err


_TUNED = {}


def _tune(x, W, A, B, s, Wm, y):
    merge_cfg, err = _pick(
        _MERGE_CFGS, lambda c: (lambda: _run_merge(c, W, A, B, Wm, s)), 20)
    if merge_cfg is None:
        raise RuntimeError("no merge kernel variant ran") from err
    _run_merge(merge_cfg, W, A, B, Wm, s)

    def make(c):
        return lambda: _run_gemm(c[0], c[1], x, Wm, y)

    gemm = None
    major = torch.cuda.get_device_capability(x.device)[0]
    if major >= 9 and TensorDescriptor is not None:
        cfgs = _BLACKWELL_CFGS if major >= 10 else _HOPPER_CFGS
        gemm, err = _pick([("tma", c) for c in cfgs], make, 5)
    if gemm is None:
        gemm, err = _pick([("ptr", c) for c in _PTR_CFGS], make, 5)
    if gemm is None:
        raise RuntimeError("no GEMM kernel variant ran") from err
    return merge_cfg, gemm


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    s = float(s)
    Wm = torch.empty_like(W)
    y = torch.empty((x.shape[0], W.shape[0]), dtype=torch.float16, device=x.device)

    key = x.device.index
    tuned = _TUNED.get(key)
    if tuned is None:
        tuned = _TUNED[key] = _tune(x, W, A, B, s, Wm, y)

    merge_cfg, (kind, gemm_cfg) = tuned
    _run_merge(merge_cfg, W, A, B, Wm, s)
    _run_gemm(kind, gemm_cfg, x, Wm, y)
    return y
