"""q4_linear: y = x @ W.T with 4-bit W, one fp16 scale per 32 columns, in Triton.

Two designs are implemented:
  * fused:     each matmul tile loads packed nibbles and dequantizes them in the SM
               (W traffic is 4x smaller, one kernel launch);
  * two-stage: dequantize W once to an fp16 scratch buffer, then run a plain fp16 matmul.
Which one wins, and with which tile size, depends on the GPU (SM count, L2 bandwidth, mma vs
wgmma). The first call therefore compiles every candidate, checks each against the float32
reference on synthetic data, times them and keeps the fastest. Later calls go straight to the
winner. W is dequantized on every call; nothing derived from the inputs is cached.

Not executed or benchmarked by the author: speed and accuracy still have to be measured.
"""
import statistics
import time

import torch
import triton
import triton.language as tl

M, N, K, GROUP = 2048, 4096, 4096, 32

# Nibble -> fp16 without int-to-float conversions: 0x4C00 is 16.0 in fp16 and one unit is
# bit 6 there, so (0x4C00 | nibble << 6) is exactly 16 + nibble. Subtracting 24 is exact.


@triton.jit
def _fused_kernel(x_ptr, w_ptr, s_ptr, y_ptr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  HB: tl.constexpr, STEPS: tl.constexpr, TILES_M: tl.constexpr,
                  SWAP: tl.constexpr):
    pid = tl.program_id(0)
    rows = (pid % TILES_M) * BM + tl.arange(0, BM)
    cols = (pid // TILES_M) * BN + tl.arange(0, BN)
    kb = tl.arange(0, HB)

    x_ptrs = x_ptr + rows[:, None] * 4096 + tl.arange(0, BK)[None, :]
    w_ptrs = w_ptr + cols[:, None] * 2048 + kb[None, :]
    s_ptrs = s_ptr + cols * 128

    if SWAP:
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, STEPS):
        x = tl.load(x_ptrs + k * BK)
        b = tl.load(w_ptrs + k * HB).to(tl.int16)

        if BK == 32:
            s = tl.load(s_ptrs + k)[:, None]
        else:  # BK == 64: two scale groups per step, 16 bytes each
            s0 = tl.load(s_ptrs + 2 * k)
            s1 = tl.load(s_ptrs + 2 * k + 1)
            s = tl.where(kb[None, :] < 16, s0[:, None], s1[:, None])

        lo = (((b << 6) & 0x3C0) | 0x4C00).to(tl.int16).to(tl.float16, bitcast=True)
        hi = (((b << 2) & 0x3C0) | 0x4C00).to(tl.int16).to(tl.float16, bitcast=True)
        lo = (lo - 24.0) * s
        hi = (hi - 24.0) * s
        w = tl.reshape(tl.join(lo, hi), (BN, BK))

        if SWAP:
            acc += tl.dot(w, tl.trans(x))
        else:
            acc += tl.dot(x, tl.trans(w))

    y_ptrs = y_ptr + rows[:, None] * 4096 + cols[None, :]
    if SWAP:
        tl.store(y_ptrs, tl.trans(acc).to(tl.float16))
    else:
        tl.store(y_ptrs, acc.to(tl.float16))


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, out_ptr, BR: tl.constexpr):
    # One packed byte becomes two fp16 values, written together as one int32.
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    g = tl.arange(0, 128)
    c = tl.arange(0, 16)
    off = rows[:, None, None] * 2048 + g[None, :, None] * 16 + c[None, None, :]

    b = tl.load(w_ptr + off).to(tl.int16)
    s = tl.load(s_ptr + rows[:, None] * 128 + g[None, :])[:, :, None]

    lo = (((b << 6) & 0x3C0) | 0x4C00).to(tl.int16).to(tl.float16, bitcast=True)
    hi = (((b << 2) & 0x3C0) | 0x4C00).to(tl.int16).to(tl.float16, bitcast=True)
    lo = (lo - 24.0) * s
    hi = (hi - 24.0) * s

    lo_bits = lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi_bits = hi.to(tl.int16, bitcast=True).to(tl.int32) << 16
    tl.store(out_ptr + off, lo_bits | hi_bits)


@triton.jit
def _matmul_kernel(x_ptr, w_ptr, y_ptr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   STEPS: tl.constexpr, TILES_M: tl.constexpr):
    pid = tl.program_id(0)
    rows = (pid % TILES_M) * BM + tl.arange(0, BM)
    cols = (pid // TILES_M) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)

    x_ptrs = x_ptr + rows[:, None] * 4096 + ks[None, :]
    w_ptrs = w_ptr + cols[:, None] * 4096 + ks[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for k in range(0, STEPS):
        x = tl.load(x_ptrs + k * BK)
        w = tl.load(w_ptrs + k * BK)
        acc += tl.dot(x, tl.trans(w))

    y_ptrs = y_ptr + rows[:, None] * 4096 + cols[None, :]
    tl.store(y_ptrs, acc.to(tl.float16))


def _run_fused(x, Wq, scale, cfg):
    bm, bn, bk, warps, stages, swap = cfg
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    tiles_m = M // bm
    _fused_kernel[(tiles_m * (N // bn),)](
        x, Wq, scale, y,
        BM=bm, BN=bn, BK=bk, HB=bk // 2, STEPS=K // bk, TILES_M=tiles_m, SWAP=swap,
        num_warps=warps, num_stages=stages)
    return y


def _run_two_stage(x, Wq, scale, cfg):
    bm, bn, bk, warps, stages = cfg
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    w_packed = torch.empty((N, K // 2), dtype=torch.int32, device=x.device)
    _dequant_kernel[(N // 4,)](Wq, scale, w_packed, BR=4, num_warps=4)
    tiles_m = M // bm
    _matmul_kernel[(tiles_m * (N // bn),)](
        x, w_packed.view(torch.float16), y,
        BM=bm, BN=bn, BK=bk, STEPS=K // bk, TILES_M=tiles_m,
        num_warps=warps, num_stages=stages)
    return y


# (x rows, W rows, k per step, warps, stages[, W as the left dot operand])
_CANDIDATES = [
    (_run_fused, (128, 128, 64, 8, 3, False)),
    (_run_fused, (128, 128, 64, 4, 3, False)),
    (_run_fused, (128, 128, 32, 8, 4, False)),
    (_run_fused, (256, 128, 64, 8, 3, False)),
    (_run_fused, (256, 128, 32, 8, 4, False)),
    (_run_fused, (128, 256, 64, 8, 3, False)),
    (_run_fused, (256, 256, 64, 16, 3, False)),
    (_run_fused, (256, 128, 64, 8, 3, True)),
    (_run_fused, (128, 128, 64, 8, 3, True)),
    (_run_two_stage, (128, 128, 64, 8, 4)),
    (_run_two_stage, (128, 128, 64, 4, 4)),
    (_run_two_stage, (256, 128, 64, 8, 3)),
    (_run_two_stage, (256, 128, 32, 8, 4)),
    (_run_two_stage, (128, 256, 64, 8, 4)),
    (_run_two_stage, (256, 256, 64, 16, 3)),
]

_best = {}


def _reference(x, Wq, scale):
    nib = torch.stack((Wq & 15, Wq >> 4), dim=-1).reshape(N, K).float()
    W = (nib - 8.0) * scale.float().repeat_interleave(GROUP, dim=1)
    return x.float() @ W.T


def _median_time(fn, cfg, args, warmup, reps):
    for _ in range(warmup):
        fn(*args, cfg)
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(*args, cfg)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


@torch.no_grad()
def _tune(device):
    gen = torch.Generator(device=device).manual_seed(0)
    x = torch.randn((M, K), device=device, generator=gen).half()
    Wq = torch.randint(0, 256, (N, K // 2), device=device, generator=gen, dtype=torch.uint8)
    scale = (torch.rand((N, K // GROUP), device=device, generator=gen) * 0.02 + 0.005).half()
    args = (x, Wq, scale)
    ref = _reference(*args)
    ref_norm = ref.norm()

    timed, last_error = [], None
    for fn, cfg in _CANDIDATES:
        try:
            err = ((fn(*args, cfg).float() - ref).norm() / ref_norm).item()
            if not err < 3e-3:
                last_error = f"{fn.__name__}{cfg}: relative L2 error {err}"
                continue
            timed.append((_median_time(fn, cfg, args, 5, 15), fn, cfg))
        except Exception as e:  # e.g. a tile that does not fit this GPU's shared memory
            last_error = f"{fn.__name__}{cfg}: {e}"
    if not timed:
        raise RuntimeError(f"q4_linear: no kernel candidate worked; last: {last_error}")

    # Re-time the closest contenders with more repeats before choosing.
    timed.sort(key=lambda t: t[0])
    final = [(_median_time(fn, cfg, args, 5, 60), fn, cfg) for _, fn, cfg in timed[:4]]
    final.sort(key=lambda t: t[0])
    return final[0][1], final[0][2]


def q4_linear(x: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x: fp16 [2048, 4096], Wq: uint8 [4096, 2048], scale: fp16 [4096, 128] -> fp16 [2048, 4096]."""
    best = _best.get(x.device)
    if best is None:
        assert x.shape == (M, K) and x.dtype == torch.float16
        assert Wq.shape == (N, K // 2) and Wq.dtype == torch.uint8
        assert scale.shape == (N, K // GROUP) and scale.dtype == torch.float16
        best = _best[x.device] = _tune(x.device)
    fn, cfg = best
    return fn(x, Wq, scale, cfg)


if __name__ == "__main__":
    dev = torch.device("cuda", torch.cuda.current_device())
    x_ = torch.randn((M, K), device=dev).half()
    Wq_ = torch.randint(0, 256, (N, K // 2), device=dev, dtype=torch.uint8)
    scale_ = (torch.rand((N, K // GROUP), device=dev) * 0.02 + 0.005).half()
    y_ = q4_linear(x_, Wq_, scale_)
    ref_ = _reference(x_, Wq_, scale_)
    fn_, cfg_ = _best[dev]
    ms = _median_time(fn_, cfg_, (x_, Wq_, scale_), 10, 100) * 1e3
    print("picked:", fn_.__name__, cfg_)
    print("relative L2 error:", ((y_.float() - ref_).norm() / ref_.norm()).item())
    print(f"median time: {ms:.4f} ms")
