"""q4_linear: y = x @ W.T with W stored as 4-bit values and one scale per 32 columns.

Two designs are implemented:
  * two_stage: a Triton kernel expands W to fp16 once, then torch.mm (cuBLAS) multiplies.
  * fused:     one Triton kernel expands W tile by tile in registers and feeds tl.dot.
Which one wins depends on the GPU, so the first (warm-up) call times all of them on the
real inputs, drops any that does not run or disagrees numerically, and keeps the fastest.
Later calls go straight to the winner.

Nibble decode without int->float conversions: the fp16 with bits 0x4C00 | (n << 6) is
exactly 16 + n, so subtracting 24 gives n - 8 exactly.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K = 2048, 4096, 4096


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, out_ptr):
    # One program expands one row: 2048 bytes -> 4096 fp16, written as 2048 packed int32.
    row = tl.program_id(0)
    g = tl.arange(0, 128)
    c = tl.arange(0, 16)
    off = row * 2048 + g[:, None] * 16 + c[None, :]
    b = tl.load(w_ptr + off).to(tl.int16)
    s = tl.load(s_ptr + row * 128 + g)[:, None]
    lo_bits = ((b & 15) << 6) | 0x4C00
    hi_bits = ((b & 240) << 2) | 0x4C00
    lo = (lo_bits.to(tl.float16, bitcast=True) - 24.0) * s
    hi = (hi_bits.to(tl.float16, bitcast=True) - 24.0) * s
    lo32 = lo.to(tl.uint16, bitcast=True).to(tl.int32)
    hi32 = hi.to(tl.uint16, bitcast=True).to(tl.int32)
    tl.store(out_ptr + off, lo32 | (hi32 << 16))


@triton.jit
def _fused_kernel(
    x_ptr, w_ptr, s_ptr, y_ptr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    HB: tl.constexpr, G: tl.constexpr, STEPS: tl.constexpr,
):
    # HB = BK // 2 bytes per row and step, G = BK // 32 scales per row and step.
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    x_ptrs = x_ptr + rm[:, None] * 4096 + tl.arange(0, BK)[None, :]
    w_ptrs = w_ptr + rn[:, None] * 2048 + tl.arange(0, HB)[None, :]
    s_ptrs = s_ptr + rn[:, None] * 128 + tl.arange(0, G)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(STEPS):
        x = tl.load(x_ptrs)
        b = tl.load(w_ptrs).to(tl.int16)
        s = tl.load(s_ptrs)
        lo_bits = ((b & 15) << 6) | 0x4C00
        hi_bits = ((b & 240) << 2) | 0x4C00
        lo = lo_bits.to(tl.float16, bitcast=True) - 24.0
        hi = hi_bits.to(tl.float16, bitcast=True) - 24.0
        w = tl.reshape(tl.stack([lo, hi], dim=-1), (BN, BK))
        se = tl.reshape(tl.broadcast_to(s[:, :, None], (BN, G, 32)), (BN, BK))
        w = w * se
        acc = tl.dot(x, tl.trans(w), acc)
        x_ptrs += BK
        w_ptrs += HB
        s_ptrs += G
    y_ptrs = y_ptr + rm[:, None] * 4096 + rn[None, :]
    tl.store(y_ptrs, acc.to(tl.float16))


def _two_stage(x, Wq, scale):
    buf = torch.empty((N, K // 2), dtype=torch.int32, device=x.device)
    _dequant_kernel[(N,)](Wq, scale, buf, num_warps=4)
    return torch.mm(x, buf.view(torch.float16).t())


def _make_fused(bm, bn, bk, warps, stages):
    grid = (M // bm, N // bn)

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _fused_kernel[grid](
            x, Wq, scale, y,
            BM=bm, BN=bn, BK=bk, HB=bk // 2, G=bk // 32, STEPS=K // bk,
            num_warps=warps, num_stages=stages,
        )
        return y

    return run


# (BM, BN, BK, num_warps, num_stages). A large BM reuses each expanded W tile more often.
_FUSED_CONFIGS = [
    (128, 128, 64, 8, 3),
    (128, 128, 32, 8, 4),
    (256, 64, 64, 8, 3),
    (256, 64, 32, 8, 4),
    (256, 128, 64, 8, 3),
    (256, 128, 32, 8, 4),
    (128, 256, 64, 8, 3),
]

_best = None


def _time(fn, x, Wq, scale, reps=20):
    for _ in range(3):
        fn(x, Wq, scale)
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn(x, Wq, scale)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def _select(x, Wq, scale):
    ref = _two_stage(x, Wq, scale).float()
    ref_norm = ref.norm()
    best, best_t = _two_stage, _time(_two_stage, x, Wq, scale)
    for cfg in _FUSED_CONFIGS:
        fn = _make_fused(*cfg)
        try:
            err = ((fn(x, Wq, scale).float() - ref).norm() / ref_norm).item()
            if not err < 2e-3:
                continue
            t = _time(fn, x, Wq, scale)
        except Exception:
            # e.g. OutOfResources: this tile size does not fit on this GPU.
            continue
        if t < best_t:
            best, best_t = fn, t
    return best


def q4_linear(x, Wq, scale):
    global _best
    if _best is None:
        with torch.no_grad():
            _best = _select(x, Wq, scale)
    return _best(x, Wq, scale)
