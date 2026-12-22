"""
lora_linear: y = x @ W.T + s * ((x @ A.T) @ B.T)

Since (x @ A.T) @ B.T == x @ (B @ A).T, the whole expression is a single GEMM
against a merged weight:

    M = W + s * (B @ A)        (0.27 GMAC, one fused Triton kernel)
    y = x @ M.T                (137 GMAC, fp16 tensor-core GEMM)

Merging touches only W (32 MB read, 32 MB written). Applying LoRA on the
activation side would need extra passes over x and y (64 MB each) and 4x the
low-rank MACs. The rank-16 product is accumulated in fp32 and rounded to fp16
once, when M is stored.

The dense GEMM goes through torch.mm (cuBLAS), which I expect to be faster than
a hand-written Triton GEMM at this size. That choice, and the tile sizes below,
are from reasoning only: this file has not been run or timed.

The merge is redone on every call, so in-place updates to W, A, B or s are
always picked up.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _merge_lora_kernel(
    W_ptr, A_ptr, B_ptr, M_ptr,
    s,
    N_IN: tl.constexpr,
    RANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Shapes are exact multiples of the tile sizes, so no masks are needed.
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    r = tl.arange(0, RANK)

    b = tl.load(B_ptr + rows[:, None] * RANK + r[None, :])   # [BLOCK_M, RANK]
    a = tl.load(A_ptr + r[:, None] * N_IN + cols[None, :])   # [RANK, BLOCK_N]
    delta = tl.dot(b, a, out_dtype=tl.float32)               # [BLOCK_M, BLOCK_N]

    offs = rows[:, None] * N_IN + cols[None, :]
    w = tl.load(W_ptr + offs).to(tl.float32)
    tl.store(M_ptr + offs, (w + s * delta).to(tl.float16))


_BLOCK_M = 64
_BLOCK_N = 128


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    n_out, n_in = W.shape
    rank = A.shape[0]

    M = torch.empty_like(W)
    _merge_lora_kernel[(n_in // _BLOCK_N, n_out // _BLOCK_M)](
        W, A, B, M,
        float(s),
        N_IN=n_in,
        RANK=rank,
        BLOCK_M=_BLOCK_M,
        BLOCK_N=_BLOCK_N,
        num_warps=4,
    )
    return torch.mm(x, M.t())
