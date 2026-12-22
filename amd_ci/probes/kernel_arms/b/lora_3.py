import time

import torch
import triton
import triton.language as tl

# y = x @ W.T + s * ((x @ A.T) @ B.T) = x @ (W + s * B @ A).T
#
# 1) _merge_kernel folds the rank-16 update into a temporary fp16 weight (one pass over W).
# 2) _gemm_kernel runs a single fp16 tensor-core GEMM with fp32 accumulation.
# The first call times a few tile shapes for each kernel on the actual GPU and keeps the
# fastest; later calls launch the chosen variants directly. The merged weight is recomputed
# on every call, so in-place updates of W, A or B are always seen.

M, N, K, R = 8192, 4096, 4096, 16


@triton.jit
def _merge_kernel(
    W, A, B, Out, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    rows = tl.program_id(0) * BN + tl.arange(0, BN)
    cols = tl.program_id(1) * BK + tl.arange(0, BK)
    r = tl.arange(0, R)

    b = tl.load(B + rows[:, None] * R + r[None, :])
    a = tl.load(A + r[:, None] * K + cols[None, :])
    delta = tl.dot(b, a, out_dtype=tl.float32)

    offs = rows[:, None] * K + cols[None, :]
    w = tl.load(W + offs).to(tl.float32)
    tl.store(Out + offs, (w + s * delta).to(tl.float16))


@triton.jit
def _gemm_kernel(
    X, W, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Grouped tile order: tiles running together share rows of X and W in L2.
    pid = tl.program_id(0)
    num_n = N // BN
    per_group = GROUP * num_n
    pid_m = (pid // per_group) * GROUP + pid % GROUP
    pid_n = (pid % per_group) // GROUP

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)

    x_ptrs = X + rows[:, None] * K + ks[None, :]
    w_ptrs = W + cols[:, None] * K + ks[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xt = tl.load(x_ptrs)
        wt = tl.load(w_ptrs)
        acc = tl.dot(xt, tl.trans(wt), acc)
        x_ptrs += BK
        w_ptrs += BK

    tl.store(Y + rows[:, None] * N + cols[None, :], acc.to(tl.float16))


# (BN, BK, num_warps)
_MERGE_CONFIGS = [
    (64, 128, 4),
    (64, 256, 4),
    (128, 128, 4),
    (128, 128, 8),
]

# (BM, BN, BK, GROUP, num_stages, num_warps)
_GEMM_CONFIGS = [
    (128, 256, 64, 8, 4, 8),
    (128, 256, 64, 16, 4, 8),
    (128, 256, 64, 8, 5, 8),
    (128, 256, 64, 8, 3, 8),
    (128, 256, 32, 8, 6, 8),
    (256, 128, 64, 4, 4, 8),
    (256, 128, 64, 8, 4, 8),
    (256, 128, 32, 4, 6, 8),
    (128, 128, 64, 8, 4, 4),
    (128, 128, 64, 8, 4, 8),
    (128, 128, 32, 8, 6, 4),
]


def _run_merge(cfg, W, A, B, out, s):
    bn, bk, warps = cfg
    _merge_kernel[(N // bn, K // bk)](
        W, A, B, out, s,
        N=N, K=K, R=R, BN=bn, BK=bk,
        num_warps=warps,
    )


def _run_gemm(cfg, x, w, y):
    bm, bn, bk, group, stages, warps = cfg
    _gemm_kernel[((M // bm) * (N // bn),)](
        x, w, y,
        M=M, N=N, K=K, BM=bm, BN=bn, BK=bk, GROUP=group,
        num_stages=stages, num_warps=warps,
    )


def _pick(run, configs, args, rounds=4, reps=10):
    alive, last_error = [], None
    for cfg in configs:
        try:
            run(cfg, *args)  # compile + first launch
            torch.cuda.synchronize()
            alive.append(cfg)
        except Exception as e:  # e.g. too much shared memory for this GPU
            last_error = e
    if not alive:
        raise RuntimeError("no kernel configuration could run") from last_error

    best = {cfg: float("inf") for cfg in alive}
    for _ in range(rounds):  # interleaved, so clock drift affects all configs alike
        for cfg in alive:
            run(cfg, *args)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                run(cfg, *args)
            torch.cuda.synchronize()
            best[cfg] = min(best[cfg], time.perf_counter() - t0)
    return min(alive, key=best.get)


_CHOSEN = {}


def lora_linear(x, W, A, B, s):
    s = float(s)
    dev = x.device
    merged = torch.empty((N, K), dtype=torch.float16, device=dev)
    y = torch.empty((M, N), dtype=torch.float16, device=dev)

    chosen = _CHOSEN.get(dev)
    if chosen is None:
        merge_cfg = _pick(_run_merge, _MERGE_CONFIGS, (W, A, B, merged, s))
        _run_merge(merge_cfg, W, A, B, merged, s)
        gemm_cfg = _pick(_run_gemm, _GEMM_CONFIGS, (x, merged, y))
        chosen = _CHOSEN[dev] = (merge_cfg, gemm_cfg)

    _run_merge(chosen[0], W, A, B, merged, s)
    _run_gemm(chosen[1], x, merged, y)
    return y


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
    print("relative L2 error:", ((y.float() - ref).norm() / ref.norm()).item())

    for _ in range(20):
        lora_linear(x, W, A, B, s)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        lora_linear(x, W, A, B, s)
    torch.cuda.synchronize()
    print("ms per call:", (time.perf_counter() - t0) * 10)
    print("configs:", _CHOSEN)
