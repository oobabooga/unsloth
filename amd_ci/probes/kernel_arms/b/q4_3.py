# q4_linear: y = x @ W.T with 4-bit W (one scale per 32 columns).
#
# Design: expand W once into an fp16 scratch matrix with a small Triton kernel,
# then run one dense fp16 GEMM through cuBLAS (torch.mm). Decoding inside a fused
# matmul would repeat the nibble decode for every block of rows of x, while here
# each weight is decoded once per call. Nothing is cached between calls.
#
# Not run or timed by the author: speed and accuracy still have to be measured.
import torch
import triton
import triton.language as tl


@triton.jit
def _dequant_q4_kernel(
    wq_ptr,     # uint8,   16 bytes per group (32 columns)
    scale_ptr,  # float16, 1 per group
    out_ptr,    # int32,   each word holds two packed float16 (even, odd column)
    GROUPS: tl.constexpr,
):
    pid = tl.program_id(0)
    g = pid * GROUPS + tl.arange(0, GROUPS)
    b = tl.arange(0, 16)
    offs = g[:, None] * 16 + b[None, :]

    v = tl.load(wq_ptr + offs).to(tl.int32)
    s = tl.load(scale_ptr + g)[:, None]

    # The fp16 bit pattern 0x6400 | n is exactly 1024 + n for n in 0..15, so the
    # nibble becomes a float without an int-to-float conversion.
    # Subtracting 1032 gives n - 8 exactly; only the multiply rounds.
    lo = ((v & 15) | 0x6400).to(tl.int16).to(tl.float16, bitcast=True)
    hi = ((v >> 4) | 0x6400).to(tl.int16).to(tl.float16, bitcast=True)
    lo = (lo - 1032.0) * s
    hi = (hi - 1032.0) * s

    # Pack both columns into one 32-bit word so the stores are wide.
    lo_bits = lo.to(tl.uint16, bitcast=True).to(tl.uint32)
    hi_bits = hi.to(tl.uint16, bitcast=True).to(tl.uint32)
    word = lo_bits | (hi_bits << 16)
    tl.store(out_ptr + offs, word.to(tl.int32))


# 128 groups = one 4096-column row per program; with 4 warps each thread handles
# one group: a 16-byte load, one scale, and 64 bytes of output.
_GROUPS = 128


@torch.no_grad()
def q4_linear(x: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    rows, nbytes = Wq.shape
    packed = torch.empty((rows, nbytes), dtype=torch.int32, device=Wq.device)
    _dequant_q4_kernel[(scale.numel() // _GROUPS,)](
        Wq, scale, packed, GROUPS=_GROUPS, num_warps=4
    )
    W = packed.view(torch.float16)  # [rows, 2 * nbytes]
    return torch.mm(x, W.t())


def _reference(x, Wq, scale):
    lo = (Wq & 15).float()
    hi = (Wq >> 4).float()
    nib = torch.stack((lo, hi), dim=-1).reshape(Wq.shape[0], -1)
    W = (nib - 8.0) * scale.float().repeat_interleave(32, dim=1)
    return x.float() @ W.t()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2048, 4096, device="cuda", dtype=torch.float16)
    Wq = torch.randint(0, 256, (4096, 2048), device="cuda", dtype=torch.uint8)
    scale = (torch.rand(4096, 128, device="cuda") * 0.01 + 0.002).half()

    y = q4_linear(x, Wq, scale)
    ref = _reference(x, Wq, scale)
    err = ((y.float() - ref).norm() / ref.norm()).item()
    print(f"relative L2 error: {err:.3e}")
    assert y.dtype == torch.float16 and y.shape == (2048, 4096)
    assert err < 5e-3

    for _ in range(20):
        q4_linear(x, Wq, scale)
    torch.cuda.synchronize()
    times = []
    for _ in range(100):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        q4_linear(x, Wq, scale)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    print(f"median: {times[len(times) // 2] * 1000:.1f} us, min: {times[0] * 1000:.1f} us")
