"""lora_linear: y = x @ W.T + s * ((x @ A.T) @ B.T), fp16, Triton kernels.

Since x @ W.T + s * (x @ A.T) @ B.T == x @ (W + s * B @ A).T, the rank-16 update
is folded into a scratch copy of W (cheap: one pass over W), and a single large
GEMM does the rest. The merge is redone on every call, so nothing goes stale.

The first call compiles a few GEMM configurations, checks each one against
torch.mm on random data, times them, and keeps the fastest for this GPU.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K, R = 8192, 4096, 4096, 16


@triton.jit
def _merge_kernel(w_ptr, a_ptr, b_ptr, out_ptr, s,
                  N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
                  BN: tl.constexpr, BK: tl.constexpr):
    # out[n, k] = W[n, k] + s * sum_r B[n, r] * A[r, k]
    offs_n = tl.program_id(0) * BN + tl.arange(0, BN)
    offs_k = tl.program_id(1) * BK + tl.arange(0, BK)
    offs_r = tl.arange(0, R)
    b = tl.load(b_ptr + offs_n[:, None] * R + offs_r[None, :])
    a = tl.load(a_ptr + offs_r[:, None] * K + offs_k[None, :])
    acc = tl.zeros((BN, BK), dtype=tl.float32)
    acc = tl.dot(b, a, acc)
    offs = offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, (w + s * acc).to(tl.float16))


@triton.jit
def _gemm_ptr_kernel(x_ptr, w_ptr, y_ptr,
                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GROUP_M: tl.constexpr):
    # y[m, n] = sum_k x[m, k] * w[n, k]; all sizes divide evenly, so no masks.
    pid = tl.program_id(0)
    per_group = GROUP_M * (N // BN)
    pid_m = (pid // per_group) * GROUP_M + pid % GROUP_M
    pid_n = (pid % per_group) // GROUP_M

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        xt = tl.load(x_ptrs)
        wt = tl.load(w_ptrs)
        acc = tl.dot(xt, tl.trans(wt), acc)
        x_ptrs += BK
        w_ptrs += BK

    tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


@triton.jit
def _gemm_tma_kernel(x_ptr, w_ptr, y_ptr,
                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     GROUP_M: tl.constexpr, STAGES: tl.constexpr,
                     WS: tl.constexpr):
    # Same product using TMA descriptors, optionally warp specialized.
    pid = tl.program_id(0)
    per_group = GROUP_M * (N // BN)
    pid_m = (pid // per_group) * GROUP_M + pid % GROUP_M
    pid_n = (pid % per_group) // GROUP_M
    off_m = pid_m * BM
    off_n = pid_n * BN

    x_desc = tl.make_tensor_descriptor(
        x_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK])
    w_desc = tl.make_tensor_descriptor(
        w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BN, BK])
    y_desc = tl.make_tensor_descriptor(
        y_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN])

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in tl.range(0, K // BK, num_stages=STAGES, warp_specialize=WS):
        off_k = k * BK
        xt = x_desc.load([off_m, off_k])
        wt = w_desc.load([off_n, off_k])
        acc = tl.dot(xt, tl.trans(wt), acc)

    y_desc.store([off_m, off_n], acc.to(tl.float16))


def _run_ptr(x, w, y, cfg):
    bm, bn, bk, stages, warps, group = cfg
    _gemm_ptr_kernel[((M // bm) * (N // bn),)](
        x, w, y, M, N, K, BM=bm, BN=bn, BK=bk, GROUP_M=group,
        num_stages=stages, num_warps=warps)


def _run_tma(x, w, y, cfg):
    bm, bn, bk, stages, warps, group, ws = cfg
    _gemm_tma_kernel[((M // bm) * (N // bn),)](
        x, w, y, M, N, K, BM=bm, BN=bn, BK=bk, GROUP_M=group,
        STAGES=stages, WS=ws, num_stages=stages, num_warps=warps)


def _candidates(device):
    major = torch.cuda.get_device_capability(device)[0]
    # (BM, BN, BK, stages, warps, group)
    if major < 9:
        return [(_run_ptr, c) for c in (
            (128, 128, 32, 4, 4, 8),
            (128, 128, 64, 3, 4, 8),
            (128, 128, 64, 4, 4, 8),
            (128, 128, 64, 4, 8, 8),
            (128, 256, 32, 4, 8, 8),
            (128, 256, 64, 3, 8, 8),
            (256, 128, 32, 4, 8, 4),
            (256, 128, 64, 3, 8, 4),
        )]
    ws = major in (9, 10)
    cands = [
        (_run_ptr, (128, 256, 64, 3, 8, 8)),
        (_run_ptr, (128, 128, 64, 4, 4, 8)),
    ]
    cands += [(_run_tma, c + (ws,)) for c in (
        (128, 256, 64, 3, 8, 8),
        (128, 256, 64, 4, 8, 8),
        (256, 128, 64, 3, 8, 4),
        (128, 128, 64, 4, 8, 8),
        (128, 128, 64, 4, 4, 8),
    )]
    return cands


def _tune(device):
    gen = torch.Generator(device=device)
    gen.manual_seed(0)
    x = torch.randn(M, K, device=device, dtype=torch.float16, generator=gen)
    w = torch.randn(N, K, device=device, dtype=torch.float16, generator=gen)
    y = torch.empty(M, N, device=device, dtype=torch.float16)
    ref = torch.mm(x, w.t()).float()
    ref_norm = ref.norm().item()

    best, best_t, last_error = None, float("inf"), None
    for run, cfg in _candidates(device):
        try:
            y.zero_()
            run(x, w, y, cfg)
            err = (y.float() - ref).norm().item() / ref_norm
            if not err < 2e-3:
                continue
            for _ in range(3):
                run(x, w, y, cfg)
            t = float("inf")
            for _ in range(6):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                for _ in range(4):
                    run(x, w, y, cfg)
                torch.cuda.synchronize(device)
                t = min(t, time.perf_counter() - t0)
        except Exception as e:  # unsupported by this Triton version or GPU
            last_error = e
            continue
        if t < best_t:
            best, best_t = (run, cfg), t
    if best is None:
        raise RuntimeError("no working GEMM configuration") from last_error
    return best


_BEST = {}


def lora_linear(x, W, A, B, s):
    device = x.device
    best = _BEST.get(device)
    if best is None:
        with torch.no_grad(), torch.cuda.device(device):
            best = _BEST[device] = _tune(device)
    run, cfg = best

    merged = torch.empty((N, K), device=device, dtype=torch.float16)
    y = torch.empty((M, N), device=device, dtype=torch.float16)
    _merge_kernel[(N // 64, K // 128)](
        W, A, B, merged, float(s), N, K, R, BN=64, BK=128,
        num_warps=4, num_stages=1)
    run(x, merged, y, cfg)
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
    ref = xf @ W.float().t() + s * ((xf @ A.float().t()) @ B.float().t())
    print("rel L2 error:", ((y.float() - ref).norm() / ref.norm()).item())
    print("config:", {str(d): (f.__name__, c) for d, (f, c) in _BEST.items()})
    for _ in range(10):
        lora_linear(x, W, A, B, s)
    times = []
    for _ in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lora_linear(x, W, A, B, s)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    print("median ms:", sorted(times)[len(times) // 2] * 1e3)
