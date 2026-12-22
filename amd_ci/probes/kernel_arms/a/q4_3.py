"""
q4_linear: y = x @ W.T with 4-bit block-quantized W (one scale per 32 columns).

Strategy
--------
1. A Triton kernel expands the 4-bit weights to a dense float16 scratch matrix.
   This is one pass: 8 MB read, 32 MB written, 32-bit loads and 128-bit stores.
   Every weight is decoded once per call. Decoding inside a fused matmul would
   repeat the work for each row-block of x.
2. The dense half-precision GEMM (about 34 GMAC, nearly all of the runtime) goes
   to cuBLAS through torch.mm, which uses the tensor cores and accumulates in
   float32.

Nothing derived from Wq or scale is cached between calls.
"""
import torch
import triton
import triton.language as tl

GROUP = 32              # columns per scale
GROUPS_PER_BLOCK = 128  # scale groups decoded by one program


@triton.jit
def _dequant_q4_kernel(
    wq_ptr,      # int32 view of the packed nibbles: 4 words per group
    scale_ptr,   # float16, 1 per group
    out_ptr,     # float16, 32 per group
    G: tl.constexpr,
):
    # All tensors are contiguous, so the matrix is a flat list of groups.
    g = tl.program_id(0) * G + tl.arange(0, G)
    w = tl.arange(0, 4)
    k = tl.arange(0, 8)

    words = tl.load(wq_ptr + g[:, None] * 4 + w[None, :])   # [G, 4]
    s = tl.load(scale_ptr + g).to(tl.float32)               # [G]

    # Little endian, low nibble first: column j of a word is at bits 4j..4j+3.
    nib = (words[:, :, None] >> (k[None, None, :] * 4)) & 15   # [G, 4, 8]
    val = (nib - 8).to(tl.float32) * s[:, None, None]

    off = g[:, None, None] * 32 + w[None, :, None] * 8 + k[None, None, :]
    tl.store(out_ptr + off, val.to(tl.float16))


def _dequant_q4(Wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, nbytes = Wq.shape
    cols = nbytes * 2
    n_groups = rows * (cols // GROUP)
    assert cols % GROUP == 0 and scale.numel() == n_groups
    assert n_groups % GROUPS_PER_BLOCK == 0

    W = torch.empty((rows, cols), dtype=torch.float16, device=Wq.device)
    _dequant_q4_kernel[(n_groups // GROUPS_PER_BLOCK,)](
        Wq.view(torch.int32),
        scale,
        W,
        G=GROUPS_PER_BLOCK,
        num_warps=4,
    )
    return W


@torch.no_grad()
def q4_linear(x: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x: f16 [M, K], Wq: u8 [N, K/2], scale: f16 [N, K/32] -> y: f16 [M, N]."""
    W = _dequant_q4(Wq, scale)
    return torch.mm(x, W.t())


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    M, K, N = 2048, 4096, 4096
    x = torch.randn(M, K, device=dev, dtype=torch.float16)
    Wq = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
    scale = (torch.rand(N, K // GROUP, device=dev) * 0.01 + 0.002).half()

    # Reference in float32
    nib = torch.stack((Wq & 15, Wq >> 4), dim=-1).reshape(N, K).float()
    W_ref = (nib - 8) * scale.float().repeat_interleave(GROUP, dim=1)
    y_ref = x.float() @ W_ref.t()

    y = q4_linear(x, Wq, scale)
    assert y.dtype == torch.float16 and y.shape == (M, N)
    err = ((y.float() - y_ref).norm() / y_ref.norm()).item()
    print(f"relative L2 error: {err:.3e}")
    assert err < 5e-3

    for _ in range(20):
        q4_linear(x, Wq, scale)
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
