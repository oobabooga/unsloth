"""
lora_linear(x, W, A, B, s) = x @ W.T + s * ((x @ A.T) @ B.T), fp16 in/out.

Design
  1. Fold the rank-16 update into the weight: Wm = W + s * (B @ A).
     This costs 4096*4096*16 MACs, about 0.4% of the main product. Wm is 32 MB,
     so it can stay largely in L2 for the next step.
  2. Run one fp16 GEMM with fp32 accumulation: y = x @ Wm.T.

The best GEMM tile shape depends on the GPU (SM count, L2, shared memory), so
the first call on each device times the whole function for several Triton
configurations, plus the cuBLAS GEMM on the same merged weight, and keeps the
fastest. Later calls go straight to the winner, so the first call must be part
of the warm-up.

Not executed or timed by the author: the candidate list is a design choice, and
the actual ranking comes from the first-call measurement.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K, R = 8192, 4096, 4096, 16


@triton.jit
def _merge_kernel(
    w_ptr, a_ptr, b_ptr, out_ptr, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    # out[n, k] = W[n, k] + s * sum_r B[n, r] * A[r, k]
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    n = pn * BN + tl.arange(0, BN)
    k = pk * BK + tl.arange(0, BK)
    r = tl.arange(0, R)

    b = tl.load(b_ptr + n[:, None] * R + r[None, :])
    a = tl.load(a_ptr + r[:, None] * K + k[None, :])
    delta = tl.dot(b, a)  # fp32

    off = n[:, None] * K + k[None, :]
    w = tl.load(w_ptr + off).to(tl.float32)
    tl.store(out_ptr + off, (w + s * delta).to(tl.float16))


@triton.jit
def _gemm_kernel(
    x_ptr, w_ptr, y_ptr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    # y = x @ w.T, x: [M, K], w: [N, K], both row-major.
    # Shapes are exact multiples of the tile sizes, so no masks are needed.
    pid = tl.program_id(0)
    NN: tl.constexpr = N // BN
    per_group = GROUP * NN
    within = pid % per_group
    pm = (pid // per_group) * GROUP + within % GROUP
    pn = within // GROUP

    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)

    x_ptrs = x_ptr + m[:, None] * K + k[None, :]
    w_ptrs = w_ptr + n[:, None] * K + k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xt = tl.load(x_ptrs)
        wt = tl.load(w_ptrs)
        acc = tl.dot(xt, tl.trans(wt), acc)
        x_ptrs += BK
        w_ptrs += BK

    tl.store(y_ptr + m[:, None] * N + n[None, :], acc.to(tl.float16))


# (BM, BN, BK, GROUP, num_warps, num_stages)
# Configurations that do not fit a GPU's shared memory are skipped in tuning.
_CONFIGS = [
    (128, 256, 64, 8, 8, 3),
    (128, 256, 64, 8, 8, 4),
    (128, 256, 64, 16, 8, 4),
    (128, 256, 64, 8, 8, 5),
    (128, 256, 32, 8, 8, 6),
    (128, 256, 128, 8, 8, 3),
    (256, 128, 64, 4, 8, 3),
    (256, 128, 64, 4, 8, 4),
    (256, 128, 64, 8, 8, 4),
    (256, 128, 64, 4, 8, 5),
    (256, 128, 32, 4, 8, 6),
    (128, 128, 64, 8, 4, 4),
    (128, 128, 64, 16, 4, 5),
    (128, 128, 32, 8, 4, 6),
]
_CUBLAS = None  # marker: use torch.mm for the GEMM on the merged weight

_best = {}  # device index -> chosen configuration


def _run(cfg, x, W, A, B, s):
    Wm = torch.empty((N, K), dtype=torch.float16, device=x.device)
    _merge_kernel[(N // 128, K // 128)](
        W, A, B, Wm, s,
        N=N, K=K, R=R, BN=128, BK=128,
        num_warps=4, num_stages=1,
    )
    if cfg is _CUBLAS:
        return torch.mm(x, Wm.t())

    bm, bn, bk, group, warps, stages = cfg
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    _gemm_kernel[((M // bm) * (N // bn),)](
        x, Wm, y,
        N=N, K=K, BM=bm, BN=bn, BK=bk, GROUP=group,
        num_warps=warps, num_stages=stages,
    )
    return y


def _time(cfg, args, reps):
    dev = args[0].device
    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        _run(cfg, *args)
    torch.cuda.synchronize(dev)
    return (time.perf_counter() - t0) / reps


def _tune(args):
    # Compile and warm up everything, dropping configurations that do not fit.
    usable = []
    for cfg in [_CUBLAS] + _CONFIGS:
        try:
            _time(cfg, args, 3)
        except Exception:
            continue
        usable.append(cfg)
    if not usable:
        raise RuntimeError("lora_linear: no GEMM configuration could run")

    # Interleaved rounds, so clock drift does not favour one candidate.
    best_t = [float("inf")] * len(usable)
    for _ in range(4):
        for i, cfg in enumerate(usable):
            best_t[i] = min(best_t[i], _time(cfg, args, 8))

    # Re-time the leaders for longer before deciding.
    order = sorted(range(len(usable)), key=best_t.__getitem__)[:4]
    final = {i: [] for i in order}
    for _ in range(5):
        for i in order:
            final[i].append(_time(usable[i], args, 20))
    winner = min(order, key=lambda i: sorted(final[i])[len(final[i]) // 2])
    return usable[winner]


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    s = float(s)
    dev = x.device.index
    if dev not in _best:
        _best[dev] = _tune((x, W, A, B, s))
    return _run(_best[dev], x, W, A, B, s)


if __name__ == "__main__":
    torch.manual_seed(0)
    kw = dict(device="cuda", dtype=torch.float16)
    x = torch.randn(M, K, **kw)
    W = torch.randn(N, K, **kw) * 0.02
    A = torch.randn(R, K, **kw) * 0.02
    B = torch.randn(N, R, **kw) * 0.02
    s = 2.0

    y = lora_linear(x, W, A, B, s)
    xf = x.float()
    ref = xf @ W.float().T + s * ((xf @ A.float().T) @ B.float().T)
    err = ((y.float() - ref).norm() / ref.norm()).item()
    cfg = _best[x.device.index]
    print("chosen:", "cuBLAS on merged weight" if cfg is _CUBLAS else cfg)
    print(f"relative L2 error: {err:.3e}")
    assert err < 5e-3

    args = (x, W, A, B, s)
    ts = sorted(_time(cfg, args, 20) for _ in range(9))
    print(f"median time: {ts[len(ts) // 2] * 1e3:.3f} ms")
