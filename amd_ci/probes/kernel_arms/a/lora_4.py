"""
lora_linear(x, W, A, B, s) = x @ W.T + s * ((x @ A.T) @ B.T), fp16 in / fp16 out.

Strategy
  1. _merge_kernel: Wm = W + s * (B @ A), computed in fp32 and stored as fp16. This costs
     about 0.2% of the main product's FLOPs and avoids a second pass over x and y.
     It is recomputed on every call, so W, A, B and s may change freely.
  2. _matmul_kernel: y = x @ Wm.T, tensor cores with fp32 accumulation. K is the contiguous
     dimension of both operands. TMA is used on Hopper or newer when Triton supports it.

The first call autotunes the matmul kernel (compiles several variants), so it is slow.
Forward only: no autograd support.
"""
import torch
import triton
import triton.language as tl


def _matmul_configs():
    major = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 8

    def cfg(bm, bn, bk, stages, warps, tma=False):
        return triton.Config(
            {"BM": bm, "BN": bn, "BK": bk, "GROUP_M": 8, "USE_TMA": tma},
            num_stages=stages,
            num_warps=warps,
        )

    configs = [
        cfg(128, 256, 64, 3, 8),
        cfg(128, 256, 64, 4, 8),
        cfg(256, 128, 64, 3, 8),
        cfg(256, 128, 64, 4, 8),
        cfg(128, 256, 32, 5, 8),
        cfg(256, 128, 32, 5, 8),
        cfg(128, 128, 64, 4, 4),
        cfg(128, 128, 64, 4, 8),
        cfg(128, 128, 32, 5, 4),
    ]
    if major >= 9 and hasattr(tl, "make_tensor_descriptor"):
        configs += [
            cfg(128, 256, 64, 3, 8, True),
            cfg(128, 256, 64, 4, 8, True),
            cfg(256, 128, 64, 3, 8, True),
            cfg(256, 128, 64, 4, 8, True),
            cfg(128, 256, 128, 3, 8, True),
            cfg(256, 128, 128, 3, 8, True),
            cfg(128, 128, 64, 4, 4, True),
        ]
    return configs


@triton.jit
def _merge_kernel(
    w_ptr, a_ptr, b_ptr, out_ptr, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = pid_k * BK + tl.arange(0, BK)
    offs_r = tl.arange(0, R)

    b = tl.load(b_ptr + offs_n[:, None] * R + offs_r[None, :])   # [BN, R]
    a = tl.load(a_ptr + offs_r[:, None] * K + offs_k[None, :])   # [R, BK]
    w_offs = offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptr + w_offs).to(tl.float32)

    delta = tl.dot(b, a, out_dtype=tl.float32)
    tl.store(out_ptr + w_offs, (w + s * delta).to(tl.float16))


@triton.autotune(configs=_matmul_configs(), key=["M", "N", "K"])
@triton.jit
def _matmul_kernel(
    x_ptr, w_ptr, y_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    GROUP_M: tl.constexpr, USE_TMA: tl.constexpr,
):
    # Grouped tile order: concurrently running tiles share x rows / W rows in L2.
    pid = tl.program_id(0)
    num_n: tl.constexpr = N // BN
    tiles_per_group: tl.constexpr = GROUP_M * num_n
    group = pid // tiles_per_group
    rem = pid % tiles_per_group
    pid_m = group * GROUP_M + rem % GROUP_M
    pid_n = rem // GROUP_M
    m0 = pid_m * BM
    n0 = pid_n * BN

    acc = tl.zeros((BM, BN), dtype=tl.float32)

    if USE_TMA:
        x_desc = tl.make_tensor_descriptor(
            x_ptr, shape=[M, K], strides=[K, 1], block_shape=[BM, BK]
        )
        w_desc = tl.make_tensor_descriptor(
            w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BN, BK]
        )
        y_desc = tl.make_tensor_descriptor(
            y_ptr, shape=[M, N], strides=[N, 1], block_shape=[BM, BN]
        )
        for k in range(0, K, BK):
            xt = x_desc.load([m0, k])
            wt = w_desc.load([n0, k])
            acc += tl.dot(xt, tl.trans(wt), out_dtype=tl.float32)
        y_desc.store([m0, n0], acc.to(tl.float16))
    else:
        offs_m = m0 + tl.arange(0, BM)
        offs_n = n0 + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        x_ptrs = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
        for k in range(0, K, BK):
            xt = tl.load(x_ptrs)
            wt = tl.load(w_ptrs)
            acc += tl.dot(xt, tl.trans(wt), out_dtype=tl.float32)
            x_ptrs += BK
            w_ptrs += BK
        tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


_MERGE_BN = 64
_MERGE_BK = 128


def lora_linear(x, W, A, B, s):
    M, K = x.shape
    N = W.shape[0]
    R = A.shape[0]
    # The kernels load full tiles without masks, so sizes must be tile multiples.
    assert M % 2048 == 0 and N % 256 == 0 and K % 128 == 0 and R == 16, (
        "lora_linear is specialised for x [8192, 4096], W [4096, 4096], rank 16"
    )

    Wm = torch.empty((N, K), dtype=torch.float16, device=x.device)
    _merge_kernel[(N // _MERGE_BN, K // _MERGE_BK)](
        W, A, B, Wm, float(s),
        N=N, K=K, R=R, BN=_MERGE_BN, BK=_MERGE_BK,
        num_warps=4,
    )

    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    _matmul_kernel[lambda meta: ((M // meta["BM"]) * (N // meta["BN"]),)](
        x, Wm, y, M=M, N=N, K=K
    )
    return y
