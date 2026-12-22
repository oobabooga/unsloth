# q4_linear: y = x @ W.T with W stored as 4-bit values and one scale per 32 columns.
#
# Design: the product is compute bound (~69 GFLOP), while unpacking W inside the GEMM
# would repeat the nibble decoding for every row tile of x. So W is expanded exactly once
# to float16 by a streaming Triton kernel (8 MB in, 32 MB out), and the dense float16
# product then runs on the tensor cores through torch.mm (cuBLAS).
# Not benchmarked here: the split is a design choice, not a measured result.

import torch
import triton
import triton.language as tl

GROUP_COLS = 32         # columns sharing one scale
GROUPS_PER_BLOCK = 128  # one group per thread with num_warps=4


@triton.jit
def _dequant_q4_kernel(
    wq_ptr,
    scale_ptr,
    out_ptr,
    GROUPS: tl.constexpr,
    COLS: tl.constexpr,
    BYTES: tl.constexpr,
):
    # Rows are contiguous and hold a whole number of groups, so the matrix is
    # handled as one flat list of (16 bytes -> 32 float16) groups.
    pid = tl.program_id(0)
    g = pid * GROUPS + tl.arange(0, GROUPS)

    s = tl.load(scale_ptr + g).to(tl.float32)[:, None]
    b = tl.load(wq_ptr + g[:, None] * BYTES + tl.arange(0, BYTES)[None, :])

    lo = (b & 0xF).to(tl.int32) - 8
    hi = ((b >> 4) & 0xF).to(tl.int32) - 8

    lo_f = (lo.to(tl.float32) * s).to(tl.float16)
    hi_f = (hi.to(tl.float32) * s).to(tl.float16)

    # Interleave: low nibble = even column, high nibble = odd column.
    w = tl.join(lo_f, hi_f).reshape(GROUPS, COLS)

    tl.store(out_ptr + g[:, None] * COLS + tl.arange(0, COLS)[None, :], w)


@torch.no_grad()
def q4_linear(x: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    out_features, n_bytes = Wq.shape
    in_features = n_bytes * 2
    n_groups = scale.numel()

    assert n_groups * GROUP_COLS == out_features * in_features
    assert n_groups % GROUPS_PER_BLOCK == 0

    # Served by the caching allocator after the first call.
    W = torch.empty((out_features, in_features), dtype=torch.float16, device=x.device)

    _dequant_q4_kernel[(n_groups // GROUPS_PER_BLOCK,)](
        Wq,
        scale,
        W,
        GROUPS=GROUPS_PER_BLOCK,
        COLS=GROUP_COLS,
        BYTES=GROUP_COLS // 2,
        num_warps=4,
    )

    return torch.mm(x, W.t())


if __name__ == "__main__":
    torch.manual_seed(0)
    M, K, N = 2048, 4096, 4096
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    Wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    scale = (torch.rand(N, K // 32, device="cuda") * 0.01 + 0.002).half()

    y = q4_linear(x, Wq, scale)

    nib = torch.stack((Wq & 0xF, Wq >> 4), dim=-1).reshape(N, K).float() - 8.0
    W_ref = nib * scale.float().repeat_interleave(32, dim=1)
    ref = x.float() @ W_ref.t()
    err = ((y.float() - ref).norm() / ref.norm()).item()
    print(f"relative L2 error: {err:.3e}")
    assert y.dtype == torch.float16 and y.shape == (M, N) and err < 5e-3

    for _ in range(20):
        q4_linear(x, Wq, scale)
    torch.cuda.synchronize()

    times = []
    for _ in range(50):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        q4_linear(x, Wq, scale)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    print(f"median time: {times[len(times) // 2]:.4f} ms")
