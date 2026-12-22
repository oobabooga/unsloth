"""
lora_linear(x, W, A, B, s): y = x @ W.T + s * ((x @ A.T) @ B.T)

Design:
  1. Fold the rank-16 update into the weight: Wm = W + s * (B @ A). This costs about 0.2% of the
     multiplies of the main product, touches only W (half the size of x), and leaves Wm warm in L2.
     It is redone on every call, so in-place changes to W / A / B / s are always respected.
  2. One tensor-core GEMM y = x @ Wm.T with fp16 operands and an fp32 accumulator, no masks,
     constant strides, and an L2-friendly program order.

The first call on each GPU model compiles and times a few tile configurations and keeps the fastest,
so the warm-up call takes a while (kernel compilation). Later calls are just two kernel launches.
The code was written without a GPU at hand: neither speed nor accuracy has been measured yet.
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_kernel(
    w_ptr, a_ptr, b_ptr, out_ptr, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_k = K // BK
    pid_n = pid // num_k
    pid_k = pid % num_k

    off_n = pid_n * BN + tl.arange(0, BN)
    off_k = pid_k * BK + tl.arange(0, BK)
    off_r = tl.arange(0, R)

    b = tl.load(b_ptr + off_n[:, None] * R + off_r[None, :])
    a = tl.load(a_ptr + off_r[:, None] * K + off_k[None, :])
    delta = tl.dot(b, a, out_dtype=tl.float32)

    w_off = off_n[:, None] * K + off_k[None, :]
    w = tl.load(w_ptr + w_off).to(tl.float32)
    tl.store(out_ptr + w_off, (w + s * delta).to(tl.float16))


@triton.jit
def _gemm_kernel(
    x_ptr, w_ptr, y_ptr, group,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = N // BN
    span = group * num_n
    gid = pid // span
    rem = pid - gid * span
    pid_m = gid * group + rem % group
    pid_n = rem // group

    off_m = pid_m * BM + tl.arange(0, BM)
    off_n = pid_n * BN + tl.arange(0, BN)
    off_k = tl.arange(0, BK)

    x_ptrs = x_ptr + off_m[:, None] * K + off_k[None, :]
    w_ptrs = w_ptr + off_n[:, None] * K + off_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        xt = tl.load(x_ptrs)
        wt = tl.load(w_ptrs)
        acc += tl.dot(xt, tl.trans(wt), out_dtype=tl.float32)
        x_ptrs += BK
        w_ptrs += BK

    tl.store(y_ptr + off_m[:, None] * N + off_n[None, :], acc.to(tl.float16))


# (BM, BN, BK, num_warps, num_stages)
_CONFIGS = [
    (128, 256, 64, 8, 3),
    (128, 256, 64, 8, 4),
    (256, 128, 64, 8, 3),
    (256, 128, 64, 8, 4),
    (128, 256, 32, 8, 4),
    (256, 128, 32, 8, 4),
    (128, 128, 64, 4, 3),
    (128, 128, 64, 4, 4),
    (128, 128, 32, 4, 4),
    (128, 128, 64, 8, 3),
]
_GROUPS = (4, 8, 16)
_best = {}  # (GPU name, shape) -> (config, group)


def _gemm(x, w, y, cfg, group):
    BM, BN, BK, warps, stages = cfg
    M, K = x.shape
    N = w.shape[0]
    _gemm_kernel[((M // BM) * (N // BN),)](
        x, w, y, group,
        N=N, K=K, BM=BM, BN=BN, BK=BK,
        num_warps=warps, num_stages=stages,
    )


def _time_gemm(x, w, y, cfg, group, reps=4, rounds=4):
    _gemm(x, w, y, cfg, group)  # compile + warm up
    best = float("inf")
    for _ in range(rounds):
        torch.cuda.synchronize(x.device)
        t0 = time.perf_counter()
        for _ in range(reps):
            _gemm(x, w, y, cfg, group)
        torch.cuda.synchronize(x.device)
        best = min(best, time.perf_counter() - t0)
    return best / reps


def _tune(x, w, y):
    results, last_err = [], None
    for cfg in _CONFIGS:
        try:
            results.append((_time_gemm(x, w, y, cfg, 8), cfg, 8))
        except Exception as e:  # e.g. not enough shared memory on this GPU
            last_err = e
    if not results:
        raise RuntimeError("no GEMM configuration could run on this GPU") from last_err
    results.sort(key=lambda r: r[0])

    # Re-time the leaders over the program-order group size.
    final = []
    for _, cfg, _ in results[:3]:
        for group in _GROUPS:
            final.append((_time_gemm(x, w, y, cfg, group, reps=8, rounds=5), cfg, group))
    _, cfg, group = min(final, key=lambda r: r[0])
    return cfg, group


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    M, K = x.shape
    N = W.shape[0]
    R = A.shape[0]

    merged = torch.empty_like(W)
    _merge_kernel[((N // 128) * (K // 128),)](
        W, A, B, merged, float(s),
        N=N, K=K, R=R, BN=128, BK=128,
        num_warps=4, num_stages=1,
    )

    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    key = (torch.cuda.get_device_name(x.device), M, N, K)
    choice = _best.get(key)
    if choice is None:
        assert M % 256 == 0 and N % 256 == 0 and K % 128 == 0 and R == 16, (
            "lora_linear is specialised for x [8192, 4096], W [4096, 4096], rank 16"
        )
        choice = _best[key] = _tune(x, merged, y)
    _gemm(x, merged, y, choice[0], choice[1])
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(8192, 4096, device=dev, dtype=torch.float16)
    W = torch.randn(4096, 4096, device=dev, dtype=torch.float16) * 0.02
    A = torch.randn(16, 4096, device=dev, dtype=torch.float16) * 0.02
    B = torch.randn(4096, 16, device=dev, dtype=torch.float16) * 0.02
    s = 2.0

    y = lora_linear(x, W, A, B, s)
    xf, Wf, Af, Bf = x.float(), W.float(), A.float(), B.float()
    ref = xf @ Wf.T + s * ((xf @ Af.T) @ Bf.T)
    print("relative L2 error:", ((y.float() - ref).norm() / ref.norm()).item())
    print("chosen config:", _best)

    times = []
    for _ in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lora_linear(x, W, A, B, s)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    print("median ms:", sorted(times)[len(times) // 2] * 1e3)
