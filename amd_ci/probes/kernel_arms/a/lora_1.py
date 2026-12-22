import torch
import triton
import triton.language as tl

# y = x @ W.T + s * (x @ A.T) @ B.T  ==  x @ (W + s * B @ A).T
# 1) A cheap rank-16 merge writes W' = W + s * B @ A (bandwidth bound, and it
#    leaves W' hot in L2).
# 2) A single large tensor-core matmul computes x @ W'.T.


@triton.jit
def _merge_kernel(
    W, A, B, out, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    n = pn * BN + tl.arange(0, BN)
    k = pk * BK + tl.arange(0, BK)
    r = tl.arange(0, R)

    b = tl.load(B + n[:, None] * R + r[None, :])   # [BN, R]
    a = tl.load(A + r[:, None] * K + k[None, :])   # [R, BK]
    d = tl.dot(b, a)                               # float32 [BN, BK]

    off = n[:, None] * K + k[None, :]
    w = tl.load(W + off).to(tl.float32)
    tl.store(out + off, (w + d * s).to(tl.float16))


def _cfg(bm, bn, bk, g, stages, warps):
    return triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "GROUP_M": g},
        num_stages=stages,
        num_warps=warps,
    )


# Tuned once, on the first (warm-up) call; the best config is cached afterwards.
@triton.autotune(
    configs=[
        _cfg(128, 256, 64, 8, 3, 8),
        _cfg(128, 256, 64, 16, 3, 8),
        _cfg(128, 256, 64, 8, 4, 8),
        _cfg(128, 256, 32, 8, 5, 8),
        _cfg(256, 128, 64, 8, 3, 8),
        _cfg(256, 128, 64, 8, 4, 8),
        _cfg(256, 128, 32, 8, 5, 8),
        _cfg(128, 128, 64, 8, 4, 4),
        _cfg(128, 128, 32, 8, 5, 4),
    ],
    key=["M", "N", "K"],
)
@triton.jit
def _matmul_kernel(
    X, W, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # All dimensions are exact multiples of the tile sizes: no masks needed.
    pid = tl.program_id(0)
    num_n = N // BN
    per_group = GROUP_M * num_n
    in_group = pid % per_group
    pm = (pid // per_group) * GROUP_M + in_group % GROUP_M
    pn = in_group // GROUP_M

    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)

    x_ptr = X + m[:, None] * K + k[None, :]        # [BM, BK]
    w_ptr = W + k[:, None] + n[None, :] * K        # [BK, BN], i.e. W.T

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        xt = tl.load(x_ptr)
        wt = tl.load(w_ptr)
        acc = tl.dot(xt, wt, acc)
        x_ptr += BK
        w_ptr += BK

    tl.store(Y + m[:, None] * N + n[None, :], acc.to(tl.float16))


_MERGE_BN = 64
_MERGE_BK = 128


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    M, K = x.shape
    N = W.shape[0]
    R = A.shape[0]

    merged = torch.empty((N, K), dtype=torch.float16, device=x.device)
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)

    _merge_kernel[(N // _MERGE_BN, K // _MERGE_BK)](
        W, A, B, merged, float(s),
        N=N, K=K, R=R, BN=_MERGE_BN, BK=_MERGE_BK,
        num_warps=4,
    )

    _matmul_kernel[lambda meta: ((M // meta["BM"]) * (N // meta["BN"]),)](
        x, merged, y, M=M, N=N, K=K,
    )
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    W = torch.randn(4096, 4096, device="cuda", dtype=torch.float16) * 0.02
    A = torch.randn(16, 4096, device="cuda", dtype=torch.float16) * 0.02
    B = torch.randn(4096, 16, device="cuda", dtype=torch.float16) * 0.02
    s = 2.0

    y = lora_linear(x, W, A, B, s)
    xf = x.float()
    ref = xf @ W.float().T + s * ((xf @ A.float().T) @ B.float().T)
    print("rel L2 error:", ((y.float() - ref).norm() / ref.norm()).item())

    for _ in range(20):
        lora_linear(x, W, A, B, s)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(100):
        lora_linear(x, W, A, B, s)
    end.record()
    torch.cuda.synchronize()
    print("ms per call:", start.elapsed_time(end) / 100)
