"""lora_linear: y = x @ W.T + s * ((x @ A.T) @ B.T), float16 in/out, float32 accumulation.

Design: since y = x @ (W + s * B @ A).T, the LoRA term is folded into the weight first.
  1. _merge_kernel: Wm = W + s * (B @ A), a single memory-bound pass over W, redone every
     call, so in-place changes to W / A / B / s are always picked up.
  2. _gemm_kernel:  y = x @ Wm.T, tensor cores with float32 accumulators.
Wm is rounded to float16 (relative rounding about 2^-11, well inside the 5e-3 tolerance).

The first call autotunes the GEMM tile shape on the actual GPU, so warm-up must include at
least one call. Configs that do not fit the GPU's shared memory are skipped by the tuner.

Not benchmarked or run by the author: speed and accuracy still need to be measured.
"""
import torch
import triton
import triton.language as tl

_M, _N, _K, _R = 8192, 4096, 4096, 16


@triton.jit
def _merge_kernel(
    w_ptr, a_ptr, b_ptr, out_ptr, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr,
):
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    n = pn * BN + tl.arange(0, BN)
    k = pk * BK + tl.arange(0, BK)
    r = tl.arange(0, R)

    b = tl.load(b_ptr + n[:, None] * R + r[None, :])      # [BN, R]
    a = tl.load(a_ptr + r[:, None] * K + k[None, :])      # [R, BK]
    delta = tl.dot(b, a)                                  # float32 [BN, BK]

    offs = n[:, None] * K + k[None, :]
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(out_ptr + offs, (w + s * delta).to(tl.float16))


def _cfg(bm, bn, bk, group, warps, stages):
    return triton.Config(
        {"BM": bm, "BN": bn, "BK": bk, "GROUP": group},
        num_warps=warps,
        num_stages=stages,
    )


_CONFIGS = [
    # large tiles: least L2 traffic per FLOP, one program per SM
    _cfg(256, 128, 64, 8, 8, 3),
    _cfg(256, 128, 64, 8, 8, 4),
    _cfg(256, 128, 64, 4, 8, 4),
    _cfg(256, 128, 64, 8, 8, 5),
    _cfg(256, 128, 32, 8, 8, 6),
    _cfg(128, 256, 64, 8, 8, 3),
    _cfg(128, 256, 64, 8, 8, 4),
    _cfg(128, 256, 64, 16, 8, 4),
    _cfg(128, 256, 64, 8, 8, 5),
    _cfg(128, 256, 32, 8, 8, 6),
    # smaller tiles: better load balance on some SM counts
    _cfg(128, 128, 64, 8, 4, 3),
    _cfg(128, 128, 64, 8, 4, 4),
    _cfg(128, 128, 64, 16, 8, 4),
    _cfg(128, 128, 32, 8, 4, 4),
    _cfg(128, 128, 32, 8, 4, 6),
]


@triton.autotune(configs=_CONFIGS, key=["M", "N", "K"])
@triton.jit
def _gemm_kernel(
    x_ptr, w_ptr, y_ptr,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, GROUP: tl.constexpr,
):
    # Grouped tile order: neighbouring programs share x rows and W rows in L2.
    # All tile counts are divisible by GROUP, so no remainder handling is needed.
    pid = tl.program_id(0)
    per_group = GROUP * (N // BN)
    pm = (pid // per_group) * GROUP + pid % GROUP
    pn = (pid % per_group) // GROUP

    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)

    # Both operands are contiguous along K, the reduction dimension.
    x_ptrs = x_ptr + m[:, None] * K + k[None, :]
    w_ptrs = w_ptr + n[:, None] * K + k[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        xt = tl.load(x_ptrs)
        wt = tl.load(w_ptrs)
        acc = tl.dot(xt, tl.trans(wt), acc)
        x_ptrs += BK
        w_ptrs += BK

    tl.store(y_ptr + m[:, None] * N + n[None, :], acc.to(tl.float16))


def _gemm_grid(meta):
    return ((_M // meta["BM"]) * (_N // meta["BN"]),)


_MERGE_BN, _MERGE_BK = 128, 128
_MERGE_GRID = (_N // _MERGE_BN, _K // _MERGE_BK)


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    assert x.shape == (_M, _K) and W.shape == (_N, _K)
    assert A.shape == (_R, _K) and B.shape == (_N, _R)

    merged = torch.empty((_N, _K), dtype=torch.float16, device=x.device)
    y = torch.empty((_M, _N), dtype=torch.float16, device=x.device)

    _merge_kernel[_MERGE_GRID](
        W, A, B, merged, float(s),
        N=_N, K=_K, R=_R, BN=_MERGE_BN, BK=_MERGE_BK,
        num_warps=4, num_stages=1,
    )
    _gemm_kernel[_gemm_grid](x, merged, y, M=_M, N=_N, K=_K)
    return y
