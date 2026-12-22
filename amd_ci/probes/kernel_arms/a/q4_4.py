import torch
import triton
import triton.language as tl

# Strategy:
#   1. A Triton kernel expands the 4-bit weights to a float16 matrix. It reads 8 MB and writes
#      32 MB, and each pair of float16 values is packed into one 32-bit store.
#   2. The dense float16 product runs through torch.mm (cuBLAS), which runs near tensor-core peak
#      for this shape and accumulates in float32.
# The weights are expanded on every call; nothing is cached between calls.

GROUP_BYTES = 16         # 32 columns share one scale = 16 packed bytes
GROUPS_PER_BLOCK = 512   # 4 rows of 128 groups per program


@triton.jit
def _dequant_kernel(
    wq_ptr,      # uint8,   [rows * cols / 2]
    scale_ptr,   # float16, [rows * cols / 32]
    out_ptr,     # int32 view of the float16 output, [rows * cols / 2]
    BLOCK_G: tl.constexpr,
    GB: tl.constexpr,
):
    pid = tl.program_id(0)
    g = pid * BLOCK_G + tl.arange(0, BLOCK_G)
    offs = g[:, None] * GB + tl.arange(0, GB)[None, :]

    b = tl.load(wq_ptr + offs).to(tl.int32)
    s = tl.load(scale_ptr + g).to(tl.float32)[:, None]

    lo = ((b & 15) - 8).to(tl.float32) * s
    hi = (((b >> 4) & 15) - 8).to(tl.float32) * s

    lo_bits = lo.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi_bits = hi.to(tl.float16).to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF

    # Little endian: the low half is the even column, the high half is the odd column.
    tl.store(out_ptr + offs, lo_bits | (hi_bits << 16))


@torch.no_grad()
def q4_linear(x: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, packed_cols = Wq.shape
    W = torch.empty((rows, packed_cols * 2), dtype=torch.float16, device=Wq.device)

    n_groups = rows * packed_cols // GROUP_BYTES
    # The exact shapes divide evenly, so no bounds masks are needed in the kernel.
    assert n_groups % GROUPS_PER_BLOCK == 0

    _dequant_kernel[(n_groups // GROUPS_PER_BLOCK,)](
        Wq,
        scale,
        W.view(torch.int32),
        BLOCK_G=GROUPS_PER_BLOCK,
        GB=GROUP_BYTES,
        num_warps=4,
    )
    return torch.mm(x, W.t())


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(2048, 4096, device=dev, dtype=torch.float16)
    Wq = torch.randint(0, 256, (4096, 2048), device=dev, dtype=torch.uint8)
    scale = (torch.rand(4096, 128, device=dev) * 0.01 + 0.002).to(torch.float16)

    nib = torch.stack((Wq & 15, Wq >> 4), dim=-1).reshape(4096, 4096).float()
    W_ref = (nib - 8.0) * scale.float().repeat_interleave(32, dim=1)
    ref = x.float() @ W_ref.t()

    for _ in range(20):
        y = q4_linear(x, Wq, scale)
    assert y.dtype == torch.float16 and y.shape == (2048, 4096)
    err = ((y.float() - ref).norm() / ref.norm()).item()
    print(f"relative L2 error: {err:.3e}")
    assert err < 5e-3

    n = 200
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(n):
        y = q4_linear(x, Wq, scale)
    end.record()
    torch.cuda.synchronize()
    print(f"mean time per call: {start.elapsed_time(end) / n:.4f} ms")
