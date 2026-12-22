"""
y = x @ W.T + s * ((x @ A.T) @ B.T)      (fp16 in / fp16 out, fp32 accumulation)

Since y = x @ (W + s * B @ A).T, the work is done by two Triton kernels:
  1. _merge:  W' = W + s * (B @ A), a cheap pass over W (rank 16)
  2. _mm_*:   y = x @ W'.T, one large tensor-core matmul with fp32 accumulators

The first call on each device (warm-up) times a short list of tile, warp and
stage configurations of kernel 2 on the real inputs and keeps the fastest.
Later calls launch the two kernels directly.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K, R = 8192, 4096, 4096, 16


@triton.jit
def _merge(W, A, B, out, s,
           K: tl.constexpr, R: tl.constexpr, NT_K: tl.constexpr,
           BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    n0 = (pid // NT_K) * BN
    k0 = (pid % NT_K) * BK
    rows = n0 + tl.arange(0, BN)
    cols = k0 + tl.arange(0, BK)
    r = tl.arange(0, R)
    b = tl.load(B + rows[:, None] * R + r[None, :])
    a = tl.load(A + r[:, None] * K + cols[None, :])
    off = rows[:, None] * K + cols[None, :]
    w = tl.load(W + off).to(tl.float32)
    d = tl.dot(b, a, out_dtype=tl.float32)
    tl.store(out + off, (w + s * d).to(tl.float16))


@triton.jit
def _mm_ptr(x, W, y,
            N: tl.constexpr, K: tl.constexpr,
            NT_M: tl.constexpr, GN: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Walk the tiles in column groups so concurrent programs share x and W in L2.
    pid = tl.program_id(0)
    g = pid // (NT_M * GN)
    q = pid % (NT_M * GN)
    m0 = (q // GN) * BM
    n0 = (g * GN + q % GN) * BN

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    xp = x + rm[:, None] * K + rk[None, :]
    wp = W + rn[:, None] * K + rk[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(xp)
        b = tl.load(wp)
        acc = tl.dot(a, tl.trans(b), acc)
        xp += BK
        wp += BK
    tl.store(y + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def _mm_tma(x, W, y,
            M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
            NT_M: tl.constexpr, GN: tl.constexpr,
            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Same matmul, with inputs fetched through TMA descriptors (Hopper and newer).
    pid = tl.program_id(0)
    g = pid // (NT_M * GN)
    q = pid % (NT_M * GN)
    m0 = (q // GN) * BM
    n0 = (g * GN + q % GN) * BN

    dx = tl.make_tensor_descriptor(base=x, shape=[M, K], strides=[K, 1],
                                   block_shape=[BM, BK])
    dw = tl.make_tensor_descriptor(base=W, shape=[N, K], strides=[K, 1],
                                   block_shape=[BN, BK])

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = dx.load([m0, k])
        b = dw.load([n0, k])
        acc = tl.dot(a, tl.trans(b), acc)

    rm = m0 + tl.arange(0, BM)
    rn = n0 + tl.arange(0, BN)
    tl.store(y + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


def _run_merge(W, A, B, s):
    out = torch.empty_like(W)
    bn, bk = 128, 128
    nt_k = K // bk
    _merge[((N // bn) * nt_k,)](
        W, A, B, out, s,
        K=K, R=R, NT_K=nt_k, BN=bn, BK=bk,
        num_warps=4, num_stages=1)
    return out


def _run_mm(cfg, x, W, y):
    kind, bm, bn, bk, warps, stages = cfg
    nt_m, nt_n = M // bm, N // bn
    gn = max(1, 2048 // bn)
    grid = (nt_m * nt_n,)
    if kind == "tma":
        _mm_tma[grid](x, W, y, M=M, N=N, K=K, NT_M=nt_m, GN=gn,
                      BM=bm, BN=bn, BK=bk,
                      num_warps=warps, num_stages=stages)
    else:
        _mm_ptr[grid](x, W, y, N=N, K=K, NT_M=nt_m, GN=gn,
                      BM=bm, BN=bn, BK=bk,
                      num_warps=warps, num_stages=stages)


# (kind, BM, BN, BK, num_warps, num_stages)
_COMMON = [
    ("ptr", 128, 128, 64, 8, 4),
    ("ptr", 128, 256, 64, 8, 3),
    ("ptr", 128, 256, 64, 8, 4),
    ("ptr", 256, 128, 64, 8, 3),
    ("ptr", 256, 128, 64, 8, 4),
    ("ptr", 128, 128, 64, 4, 3),
]
_AMPERE = [
    ("ptr", 128, 256, 32, 8, 4),
    ("ptr", 256, 128, 32, 8, 4),
    ("ptr", 128, 256, 32, 8, 6),
    ("ptr", 128, 128, 32, 4, 4),
    ("ptr", 128, 128, 32, 8, 5),
]
_HOPPER = [
    ("ptr", 128, 256, 64, 8, 5),
    ("ptr", 256, 128, 64, 8, 5),
]
_TMA = [
    ("tma", 128, 256, 64, 8, 3),
    ("tma", 128, 256, 64, 8, 4),
    ("tma", 256, 128, 64, 8, 3),
    ("tma", 256, 128, 64, 8, 4),
    ("tma", 128, 128, 64, 4, 3),
]

_BEST = {}


def _time(cfg, x, W, y, rounds, reps):
    best = float("inf")
    for _ in range(rounds):
        torch.cuda.synchronize(x.device)
        t = time.perf_counter()
        for _ in range(reps):
            _run_mm(cfg, x, W, y)
        torch.cuda.synchronize(x.device)
        best = min(best, (time.perf_counter() - t) / reps)
    return best


def _tune(x, W):
    major = torch.cuda.get_device_capability(x.device)[0]
    cfgs = list(_COMMON)
    if major >= 9:
        cfgs += _HOPPER
        if hasattr(tl, "make_tensor_descriptor"):
            cfgs += _TMA
    else:
        cfgs += _AMPERE

    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    ref, ref_norm = None, None
    results, last_err = [], None
    for cfg in cfgs:
        try:
            _run_mm(cfg, x, W, y)  # compile and run once
            torch.cuda.synchronize(x.device)
            if ref is None:
                ref = y.float()
                ref_norm = ref.norm().item()
            else:
                err = (y.float() - ref).norm().item()
                if not err <= 1e-3 * ref_norm:
                    continue
            results.append((_time(cfg, x, W, y, 3, 4), cfg))
        except Exception as e:  # e.g. too much shared memory on this GPU
            last_err = e
    if not results:
        raise RuntimeError("no matmul configuration could run") from last_err

    results.sort(key=lambda r: r[0])
    finals = [(_time(c, x, W, y, 6, 8), c) for _, c in results[:4]]
    return min(finals, key=lambda r: r[0])[1]


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    merged = _run_merge(W, A, B, float(s))
    cfg = _BEST.get(x.device)
    if cfg is None:
        assert x.shape == (M, K) and W.shape == (N, K)
        assert A.shape == (R, K) and B.shape == (N, R)
        cfg = _BEST[x.device] = _tune(x, merged)
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    _run_mm(cfg, x, merged, y)
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    kw = dict(device="cuda", dtype=torch.float16)
    x = torch.randn(M, K, **kw)
    W = torch.randn(N, K, **kw) * 0.02
    A = torch.randn(R, K, **kw) * 0.02
    B = torch.randn(N, R, **kw) * 0.02
    s = 2.0

    y = lora_linear(x, W, A, B, s)  # warm-up: compiles and tunes
    xf = x.float()
    ref = xf @ W.float().T + s * ((xf @ A.float().T) @ B.float().T)
    print("rel L2 error:", ((y.float() - ref).norm() / ref.norm()).item())
    print("config:", _BEST[x.device])

    ts = []
    for _ in range(50):
        torch.cuda.synchronize()
        t = time.perf_counter()
        lora_linear(x, W, A, B, s)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort()
    print(f"median: {ts[len(ts) // 2] * 1e3:.3f} ms, min: {ts[0] * 1e3:.3f} ms")
