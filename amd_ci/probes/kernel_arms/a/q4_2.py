"""
q4_linear: y = x @ W.T with 4-bit weights, one scale per group of 32 columns.

Two strategies are implemented, and the first call on each device (warm-up) times
them on the real inputs and keeps the fastest:

  * fused: one Triton kernel decodes each weight tile on the fly and feeds tl.dot.
    Weights stay 4-bit in L2, so weight traffic is about 4x lower than with fp16.
  * two-stage: a Triton kernel expands W to fp16 once, then torch.mm (cuBLAS) runs
    the GEMM. Set ALLOW_CUBLAS = False to restrict the choice to Triton-only code.

Nothing derived from Wq or scale is cached between calls, only the chosen strategy.
The first call is slow because it compiles and times every candidate.
This file has not been executed by its author; run it directly for a self-test.
"""
import time

import torch
import triton
import triton.language as tl

ALLOW_CUBLAS = True

M, N, K = 2048, 4096, 4096


@triton.jit
def _decode(b, s, R: tl.constexpr, G: tl.constexpr):
    # b: int16 [R, G * 16] packed bytes, s: fp16 [R, G] -> fp16 [R, G * 32]
    # Put the nibble in the top mantissa bits of an fp16 in [16, 32):
    # bits(0x4C00 | n << 6) == 16 + n exactly, so subtracting 24 gives n - 8
    # exactly, with no int -> float conversion instruction.
    b3 = b.reshape(R, G, 16)
    s3 = s[:, :, None]
    lo = (((b3 << 6) & 0x03C0) | 0x4C00).to(tl.float16, bitcast=True)
    hi = (((b3 << 2) & 0x03C0) | 0x4C00).to(tl.float16, bitcast=True)
    lo = (lo - 24.0) * s3
    hi = (hi - 24.0) * s3
    return tl.join(lo, hi).reshape(R, G * 32)


@triton.jit
def _fused_kernel(
    x_ptr, q_ptr, s_ptr, y_ptr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HK: tl.constexpr, G: tl.constexpr, STEPS: tl.constexpr,
):
    # HK = BK // 2 (bytes per row of a tile), G = BK // 32 (scales per row)
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)

    x_p = x_ptr + rm[:, None] * 4096 + tl.arange(0, BK)[None, :]
    q_p = q_ptr + rn[:, None] * 2048 + tl.arange(0, HK)[None, :]
    s_p = s_ptr + rn[:, None] * 128 + tl.arange(0, G)[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, STEPS):
        xt = tl.load(x_p + k * BK)
        b = tl.load(q_p + k * HK).to(tl.int16)
        s = tl.load(s_p + k * G)
        w = _decode(b, s, BN, G)
        acc += tl.dot(xt, tl.trans(w))

    tl.store(y_ptr + rm[:, None] * 4096 + rn[None, :], acc.to(tl.float16))


@triton.jit
def _dequant_kernel(q_ptr, s_ptr, w_ptr, R: tl.constexpr):
    # Each program expands R rows x 128 bytes (256 columns, 8 scales per row).
    pc = tl.program_id(0)
    row = tl.program_id(1) * R + tl.arange(0, R)
    b = tl.load(
        q_ptr + row[:, None] * 2048 + pc * 128 + tl.arange(0, 128)[None, :]
    ).to(tl.int16)
    s = tl.load(s_ptr + row[:, None] * 128 + pc * 8 + tl.arange(0, 8)[None, :])
    w = _decode(b, s, R, 8)
    tl.store(
        w_ptr + row[:, None] * 4096 + pc * 256 + tl.arange(0, 256)[None, :], w
    )


def _make_fused(bm, bn, bk, warps, stages):
    grid = (M // bm, N // bn)
    hk, g, steps = bk // 2, bk // 32, K // bk

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _fused_kernel[grid](
            x, Wq, scale, y,
            BM=bm, BN=bn, BK=bk, HK=hk, G=g, STEPS=steps,
            num_warps=warps, num_stages=stages,
        )
        return y

    return run


def _two_stage(x, Wq, scale):
    w = torch.empty((N, K), dtype=torch.float16, device=x.device)
    _dequant_kernel[(16, N // 32)](Wq, scale, w, R=32, num_warps=4)
    return torch.mm(x, w.t())


# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)
# The tile shapes differ in L2 traffic, decode work and how evenly the programs
# divide over the SM count, which is why the best one depends on the GPU.
_FUSED_CONFIGS = [
    (128, 256, 64, 8, 3),
    (128, 256, 64, 8, 2),
    (128, 256, 32, 8, 3),
    (256, 128, 64, 8, 3),
    (256, 128, 32, 8, 4),
    (128, 128, 64, 8, 3),
    (128, 128, 64, 4, 3),
    (128, 128, 32, 4, 4),
    (64, 256, 64, 4, 3),
    (64, 256, 32, 4, 4),
]

_best = {}


def _time(fn, args, calls):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(calls):
        fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / calls


def _tune(x, Wq, scale):
    args = (x, Wq, scale)

    # The two-stage result is the sanity reference for every fused config.
    ref = _two_stage(*args).float()
    ref_norm = ref.norm().item()

    candidates = [_two_stage] if ALLOW_CUBLAS else []
    last_error = None
    for cfg in _FUSED_CONFIGS:
        fn = _make_fused(*cfg)
        try:
            y = fn(*args)
            torch.cuda.synchronize()
        except Exception as e:  # does not compile or fit on this GPU
            last_error = e
            continue
        if (y.float() - ref).norm().item() > 4e-3 * ref_norm:
            continue
        candidates.append(fn)
    del ref
    if not candidates:
        raise RuntimeError("no usable q4_linear kernel") from last_error

    # Bring the clocks up, screen everything, then re-time the leaders interleaved.
    _time(candidates[0], args, 100)
    screened = []
    for i, fn in enumerate(candidates):
        _time(fn, args, 5)
        screened.append((min(_time(fn, args, 15) for _ in range(3)), i))
    screened.sort()
    finalists = [i for _, i in screened[:4]]
    samples = {i: [] for i in finalists}
    for _ in range(9):
        for i in finalists:
            samples[i].append(_time(candidates[i], args, 15))
    winner = min(finalists, key=lambda i: sorted(samples[i])[4])
    return candidates[winner]


@torch.no_grad()
def q4_linear(x, Wq, scale):
    """x fp16 [2048, 4096], Wq uint8 [4096, 2048], scale fp16 [4096, 128]
    -> fp16 [2048, 4096]"""
    fn = _best.get(x.device)
    if fn is None:
        with torch.cuda.device(x.device):
            fn = _best[x.device] = _tune(x, Wq, scale)
    return fn(x, Wq, scale)


def _reference(x, Wq, scale):
    q = Wq.to(torch.int32)
    nib = torch.stack((q & 15, q >> 4), dim=-1).reshape(N, K)
    w = (nib - 8).float() * scale.float().repeat_interleave(32, dim=1)
    return x.float() @ w.t()


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    Wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    scale = (torch.rand(N, K // 32, device="cuda") * 0.01 + 0.002).half()

    y = q4_linear(x, Wq, scale)
    ref = _reference(x, Wq, scale)
    err = ((y.float() - ref).norm() / ref.norm()).item()
    print(f"relative L2 error: {err:.2e}")
    assert err < 5e-3

    args = (x, Wq, scale)
    _time(q4_linear, args, 50)
    t = min(_time(q4_linear, args, 50) for _ in range(5))
    chosen = _best[x.device]
    print(f"strategy: {'two-stage' if chosen is _two_stage else 'fused'}")
    print(f"time per call: {t * 1e3:.3f} ms")
