import time

import torch
import triton
import triton.language as tl

M = 2048        # rows of x
N = 4096        # rows of W (output features)
K = 4096        # columns of W (input features)
KB = K // 2     # packed bytes per row of W
GROUPS = K // 32


# A nibble n is converted without an int->float instruction: 0x6400 is 1024.0 in
# fp16 with ulp 1, so bitcast(0x6400 | n) == 1024 + n exactly, and subtracting
# 1032 gives n - 8 exactly.


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, o_ptr, BR: tl.constexpr, BG: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    groups = tl.program_id(1) * BG + tl.arange(0, BG)
    cols = tl.program_id(1) * (BG * 32) + tl.arange(0, BG * 32)
    kb = tl.arange(0, 16)

    b = tl.load(
        w_ptr
        + rows[:, None, None] * 2048
        + (groups[None, :, None] * 16 + kb[None, None, :])
    ).to(tl.int16)
    s = tl.load(s_ptr + rows[:, None] * 128 + groups[None, :])[:, :, None]

    lo = ((b & 15) | 0x6400).to(tl.float16, bitcast=True) - 1032.0
    hi = (((b >> 4) & 15) | 0x6400).to(tl.float16, bitcast=True) - 1032.0
    w = tl.reshape(tl.join(lo * s, hi * s), (BR, BG * 32))
    tl.store(o_ptr + rows[:, None] * 4096 + cols[None, :], w)


@triton.jit
def _fused_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    G: tl.constexpr = BK // 32
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    kx = tl.arange(0, BK)
    kg = tl.arange(0, G)
    kb = tl.arange(0, 16)

    xp = x_ptr + rm[:, None] * 4096 + kx[None, :]
    wp = (
        w_ptr
        + rn[:, None, None] * 2048
        + (kg[None, :, None] * 16 + kb[None, None, :])
    )
    sp = s_ptr + rn[:, None] * 128 + kg[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for i in range(0, 4096 // BK):
        a = tl.load(xp + i * BK)
        b = tl.load(wp + i * (BK // 2)).to(tl.int16)
        s = tl.load(sp + i * G)[:, :, None]
        lo = ((b & 15) | 0x6400).to(tl.float16, bitcast=True) - 1032.0
        hi = (((b >> 4) & 15) | 0x6400).to(tl.float16, bitcast=True) - 1032.0
        w = tl.reshape(tl.join(lo * s, hi * s), (BN, BK))
        acc += tl.dot(a, tl.trans(w))

    tl.store(y_ptr + rm[:, None] * 4096 + rn[None, :], acc.to(tl.float16))


def _run_two_step(x, Wq, scale):
    """Triton dequantization to fp16, then a dense fp16 GEMM."""
    W = torch.empty((N, K), dtype=torch.float16, device=x.device)
    _dequant_kernel[(N // 16, GROUPS // 16)](
        Wq, scale, W, BR=16, BG=16, num_warps=4
    )
    return torch.mm(x, W.t())


def _make_fused(bm, bn, bk, warps, stages):
    grid = (M // bm, N // bn)

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _fused_kernel[grid](
            x, Wq, scale, y,
            BM=bm, BN=bn, BK=bk,
            num_warps=warps, num_stages=stages,
        )
        return y

    return run


# (BM, BN, BK, num_warps, num_stages)
_FUSED_CONFIGS = [
    (128, 128, 32, 4, 3),
    (128, 128, 64, 4, 3),
    (64, 256, 32, 4, 3),
    (128, 256, 32, 8, 3),
    (128, 256, 64, 8, 3),
    (256, 128, 32, 8, 3),
    (256, 128, 64, 8, 3),
]

_best = {}


def _tune(x, Wq, scale):
    """Runs once per device, on the first call: keep the fastest variant."""
    ready = [_run_two_step]
    for _ in range(3):
        _run_two_step(x, Wq, scale)
    for cfg in _FUSED_CONFIGS:
        fn = _make_fused(*cfg)
        try:
            for _ in range(3):
                fn(x, Wq, scale)
            torch.cuda.synchronize(x.device)
        except Exception:
            continue  # configuration does not compile or fit on this GPU
        ready.append(fn)

    times = [float("inf")] * len(ready)
    for _ in range(5):
        for i, fn in enumerate(ready):
            fn(x, Wq, scale)
            torch.cuda.synchronize(x.device)
            t0 = time.perf_counter()
            for _ in range(10):
                fn(x, Wq, scale)
            torch.cuda.synchronize(x.device)
            times[i] = min(times[i], time.perf_counter() - t0)
    return ready[times.index(min(times))]


@torch.no_grad()
def q4_linear(x: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    fn = _best.get(x.device)
    if fn is None:
        assert x.shape == (M, K) and x.dtype == torch.float16
        assert Wq.shape == (N, KB) and Wq.dtype == torch.uint8
        assert scale.shape == (N, GROUPS) and scale.dtype == torch.float16
        fn = _best[x.device] = _tune(x, Wq, scale)
    return fn(x, Wq, scale)
