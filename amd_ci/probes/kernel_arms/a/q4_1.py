import torch
import triton
import triton.language as tl

# Strategy:
#   1. A single Triton pass expands the 4-bit weights to float16. With 128 threads
#      per program, each thread can own one 32-column group: one 16-byte load,
#      one scale and 64 bytes of contiguous stores.
#   2. A float16 GEMM (cuBLAS, float32 accumulation) runs on the tensor cores.
# Dequantizing once is cheaper than fusing it into the matmul, where every
# weight tile would be decoded again for each block of rows of x.


@triton.jit
def _dequant_q4_kernel(
    wq_ptr,
    scale_ptr,
    out_ptr,
    GROUPS: tl.constexpr,       # groups per row (128)
    GROUP_BYTES: tl.constexpr,  # packed bytes per group (16)
):
    row = tl.program_id(0)
    g = tl.arange(0, GROUPS)[:, None]
    b = tl.arange(0, GROUP_BYTES)[None, :]
    c = tl.arange(0, 2 * GROUP_BYTES)[None, :]

    wq_row = wq_ptr + row * (GROUPS * GROUP_BYTES)
    scale_row = scale_ptr + row * GROUPS
    out_row = out_ptr + row * (GROUPS * GROUP_BYTES * 2)

    packed = tl.load(wq_row + g * GROUP_BYTES + b).to(tl.int32)
    s = tl.load(scale_row + g).to(tl.float32)

    lo = (((packed & 15) - 8).to(tl.float32) * s).to(tl.float16)
    hi = ((((packed >> 4) & 15) - 8).to(tl.float32) * s).to(tl.float16)

    # The low nibble is the even column, the high nibble is the odd column.
    vals = tl.interleave(lo, hi)
    tl.store(out_row + g * (2 * GROUP_BYTES) + c, vals)


@torch.no_grad()
def q4_linear(x: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    n_out, n_bytes = Wq.shape
    groups = scale.shape[1]

    W = torch.empty((n_out, n_bytes * 2), dtype=torch.float16, device=x.device)
    _dequant_q4_kernel[(n_out,)](
        Wq,
        scale,
        W,
        GROUPS=groups,
        GROUP_BYTES=n_bytes // groups,
        num_warps=4,
    )
    return torch.mm(x, W.t())
