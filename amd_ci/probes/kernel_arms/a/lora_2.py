import time

import torch
import triton
import triton.language as tl

try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except Exception:
    TensorDescriptor = None

# y = x @ W.T + s * (x @ A.T) @ B.T  ==  x @ (W + s * B @ A).T
# 1) a cheap kernel folds the rank-16 update into a scratch copy of W (every call)
# 2) one large tensor-core GEMM (fp16 inputs, fp32 accumulation) gives the output
# The first call times a few tile configurations on the actual GPU and keeps the
# fastest. Shapes are fixed multiples of every tile size, so no masks are needed.


@triton.jit
def _merge_kernel(w_ptr, a_ptr, b_ptr, out_ptr, s,
                  K: tl.constexpr, R: tl.constexpr,
                  BN: tl.constexpr, BK: tl.constexpr):
    n0 = tl.program_id(0) * BN
    k0 = tl.program_id(1) * BK
    ns = n0 + tl.arange(0, BN)
    ks = k0 + tl.arange(0, BK)
    rs = tl.arange(0, R)
    b = tl.load(b_ptr + ns[:, None] * R + rs[None, :])
    a = tl.load(a_ptr + rs[:, None] * K + ks[None, :])
    off = ns[:, None] * K + ks[None, :]
    w = tl.load(w_ptr + off).to(tl.float32)
    d = tl.dot(b, a, out_dtype=tl.float32)
    tl.store(out_ptr + off, (w + s * d).to(tl.float16))


@triton.jit
def _gemm_kernel(x_ptr, w_ptr, y_ptr, group,
                 M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    n_tiles = N // BN
    per_group = group * n_tiles
    gid = pid // per_group
    r = pid - gid * per_group
    m0 = (gid * group + r % group) * BM
    n0 = (r // group) * BN

    ms = m0 + tl.arange(0, BM)
    ns = n0 + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    xp = x_ptr + ms[:, None] * K + ks[None, :]
    wp = w_ptr + ns[:, None] * K + ks[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = tl.load(xp)
        w = tl.load(wp)
        acc = tl.dot(x, tl.trans(w), acc)
        xp += BK
        wp += BK

    tl.store(y_ptr + ms[:, None] * N + ns[None, :], acc.to(tl.float16))


@triton.jit
def _gemm_tma_kernel(x_desc, w_desc, y_ptr, group,
                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    n_tiles = N // BN
    per_group = group * n_tiles
    gid = pid // per_group
    r = pid - gid * per_group
    m0 = (gid * group + r % group) * BM
    n0 = (r // group) * BN

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        x = x_desc.load([m0, k])
        w = w_desc.load([n0, k])
        acc = tl.dot(x, tl.trans(w), acc)

    ms = m0 + tl.arange(0, BM)
    ns = n0 + tl.arange(0, BN)
    tl.store(y_ptr + ms[:, None] * N + ns[None, :], acc.to(tl.float16))


def _merge(W, A, B, s, out):
    N, K = W.shape
    BN, BK = 64, 128
    _merge_kernel[(N // BN, K // BK)](
        W, A, B, out, float(s),
        K=K, R=A.shape[0], BN=BN, BK=BK,
        num_warps=4, num_stages=2,
    )


def _gemm(x, W, y, cfg):
    tma, BM, BN, BK, warps, stages, group = cfg
    M, K = x.shape
    N = W.shape[0]
    grid = ((M // BM) * (N // BN),)
    if tma:
        xd = TensorDescriptor.from_tensor(x, [BM, BK])
        wd = TensorDescriptor.from_tensor(W, [BN, BK])
        _gemm_tma_kernel[grid](
            xd, wd, y, group, M=M, N=N, K=K, BM=BM, BN=BN, BK=BK,
            num_warps=warps, num_stages=stages,
        )
    else:
        _gemm_kernel[grid](
            x, W, y, group, M=M, N=N, K=K, BM=BM, BN=BN, BK=BK,
            num_warps=warps, num_stages=stages,
        )


# (BM, BN, BK, num_warps, num_stages)
_PTR_CONFIGS = [
    (128, 256, 64, 8, 3),
    (128, 256, 64, 8, 4),
    (256, 128, 64, 8, 3),
    (256, 128, 64, 8, 4),
    (128, 256, 32, 8, 4),
    (128, 256, 32, 8, 6),
    (256, 128, 32, 8, 5),
    (128, 128, 64, 8, 4),
    (128, 128, 64, 4, 4),
    (128, 128, 32, 8, 5),
    (128, 128, 32, 4, 4),
    (64, 256, 32, 8, 5),
    (64, 256, 32, 4, 4),
]
_TMA_CONFIGS = [
    (128, 256, 64, 8, 3),
    (128, 256, 64, 8, 4),
    (128, 256, 64, 4, 4),
    (256, 128, 64, 8, 3),
    (256, 128, 64, 8, 4),
    (128, 256, 128, 8, 3),
    (256, 128, 128, 8, 3),
    (128, 128, 64, 4, 4),
    (128, 128, 128, 4, 3),
]
_DEFAULT = (False, 128, 128, 32, 4, 4, 8)
_best = {}


def _time(x, W, y, cfg, reps):
    best = float("inf")
    for _ in range(reps):
        torch.cuda.synchronize(x.device)
        t = time.perf_counter()
        _gemm(x, W, y, cfg)
        torch.cuda.synchronize(x.device)
        best = min(best, time.perf_counter() - t)
    return best


def _tune(x, W, y):
    cands = [(False,) + c for c in _PTR_CONFIGS]
    if TensorDescriptor is not None and torch.cuda.get_device_capability(x.device)[0] >= 9:
        cands += [(True,) + c for c in _TMA_CONFIGS]
    results = []
    for c in cands:
        try:
            _gemm(x, W, y, c + (8,))  # compile and load
            torch.cuda.synchronize(x.device)
            for group in (4, 8, 16, 32):
                cfg = c + (group,)
                results.append((_time(x, W, y, cfg, 5), cfg))
        except Exception:
            continue  # does not fit or is unsupported on this GPU / Triton version
    if not results:
        return _DEFAULT
    results.sort(key=lambda r: r[0])
    finalists = [cfg for _, cfg in results[:6]]
    totals = {cfg: [] for cfg in finalists}
    for _ in range(15):
        for cfg in finalists:
            totals[cfg].append(_time(x, W, y, cfg, 1))
    return min(finalists, key=lambda cfg: sorted(totals[cfg])[len(totals[cfg]) // 2])


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    y = torch.empty((x.shape[0], W.shape[0]), dtype=torch.float16, device=x.device)
    Wm = torch.empty_like(W)
    _merge(W, A, B, s, Wm)
    key = (x.device, x.shape, W.shape)
    cfg = _best.get(key)
    if cfg is None:
        cfg = _best[key] = _tune(x, Wm, y)
    _gemm(x, Wm, y, cfg)
    return y
