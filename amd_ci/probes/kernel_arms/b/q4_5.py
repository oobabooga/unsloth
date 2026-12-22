"""q4_linear: y = x @ W.T with W stored as 4-bit values plus one fp16 scale per 32 columns.

Two kinds of implementation are provided:
  * fused   : one Triton GEMM that unpacks the 4-bit weights inside its K loop,
              so W is never written to memory in 16-bit form.
  * twophase: a Triton kernel unpacks W to fp16, then the fp16 GEMM is done by torch.mm.
Which one wins depends on the GPU generation, so the first call (warm-up) checks every
candidate against a float32 reference, times it on the actual GPU, and keeps the fastest.
Later calls go straight to the winner. No weights are cached between calls.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K = 2048, 4096, 4096


@triton.jit
def _nibble_to_f16(v):
    # v: int16 in [0, 15]. Places it in the mantissa of 16.0, giving 16 + v exactly,
    # then subtracts 24 to get v - 8. This avoids int -> float conversions.
    bits = ((v << 6) | 0x4C00).to(tl.int16)
    return (bits.to(tl.float16, bitcast=True) - 24.0).to(tl.float16)


@triton.jit
def _unpack(wb, s):
    # wb: uint8 [R, C], s: float16 broadcastable to [R, C]; returns float16 [R, 2 * C]
    v = wb.to(tl.int16)
    lo = (_nibble_to_f16(v & 15) * s).to(tl.float16)
    hi = (_nibble_to_f16((v >> 4) & 15) * s).to(tl.float16)
    return tl.interleave(lo, hi)


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, o_ptr, G: tl.constexpr):
    # Everything is contiguous, so W is a flat list of groups:
    # 16 packed bytes + 1 scale -> 32 fp16 values.
    g = tl.program_id(0) * G + tl.arange(0, G)
    wb = tl.load(w_ptr + g[:, None] * 16 + tl.arange(0, 16)[None, :])
    s = tl.load(s_ptr + g)
    w = _unpack(wb, s[:, None])
    tl.store(o_ptr + g[:, None] * 32 + tl.arange(0, 32)[None, :], w)


@triton.jit
def _fused_xw_kernel(x_ptr, w_ptr, s_ptr, y_ptr,
                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Output tile [BM, BN] = x[BM, K] @ W[BN, K].T
    HB: tl.constexpr = BK // 2
    G: tl.constexpr = BK // 32
    NM: tl.constexpr = M // BM
    pid = tl.program_id(0)
    rm = (pid % NM) * BM + tl.arange(0, BM)
    rn = (pid // NM) * BN + tl.arange(0, BN)
    xp = x_ptr + rm[:, None] * K + tl.arange(0, BK)[None, :]
    wp = w_ptr + rn[:, None] * (K // 2) + tl.arange(0, HB)[None, :]
    sp = s_ptr + rn[:, None] * (K // 32) + tl.arange(0, G)[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        xb = tl.load(xp)
        wb = tl.load(wp)
        sb = tl.load(sp)
        s = tl.reshape(tl.broadcast_to(sb[:, :, None], (BN, G, 16)), (BN, HB))
        w = _unpack(wb, s)
        acc = tl.dot(xb, tl.trans(w), acc)
        xp += BK
        wp += HB
        sp += G
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.float16))


@triton.jit
def _fused_wx_kernel(x_ptr, w_ptr, s_ptr, y_ptr,
                     M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Same product computed transposed: tile [BN, BM] = W[BN, K] @ x[BM, K].T.
    # With W as the first operand, Hopper and newer can keep the unpacked
    # weights in registers instead of writing them back to shared memory.
    HB: tl.constexpr = BK // 2
    G: tl.constexpr = BK // 32
    NM: tl.constexpr = M // BM
    pid = tl.program_id(0)
    rm = (pid % NM) * BM + tl.arange(0, BM)
    rn = (pid // NM) * BN + tl.arange(0, BN)
    xp = x_ptr + rm[:, None] * K + tl.arange(0, BK)[None, :]
    wp = w_ptr + rn[:, None] * (K // 2) + tl.arange(0, HB)[None, :]
    sp = s_ptr + rn[:, None] * (K // 32) + tl.arange(0, G)[None, :]
    acc = tl.zeros((BN, BM), dtype=tl.float32)
    for _ in range(0, K // BK):
        xb = tl.load(xp)
        wb = tl.load(wp)
        sb = tl.load(sp)
        s = tl.reshape(tl.broadcast_to(sb[:, :, None], (BN, G, 16)), (BN, HB))
        w = _unpack(wb, s)
        acc = tl.dot(w, tl.trans(xb), acc)
        xp += BK
        wp += HB
        sp += G
    tl.store(y_ptr + rm[None, :] * N + rn[:, None], acc.to(tl.float16))


def _twophase(x, Wq, scale):
    w = torch.empty((N, K), dtype=torch.float16, device=x.device)
    _dequant_kernel[(N * (K // 32) // 512,)](Wq, scale, w, G=512, num_warps=4)
    return torch.mm(x, w.t())


def _make_fused(kernel, bm, bn, bk, warps, stages):
    grid = ((M // bm) * (N // bn),)

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        kernel[grid](x, Wq, scale, y, M=M, N=N, K=K, BM=bm, BN=bn, BK=bk,
                     num_warps=warps, num_stages=stages)
        return y

    return run


_CANDIDATES = [_twophase] + [
    _make_fused(kernel, *cfg)
    for kernel in (_fused_xw_kernel, _fused_wx_kernel)
    for cfg in (
        # BM, BN, BK, num_warps, num_stages
        (128, 128, 64, 4, 3),
        (128, 128, 64, 8, 4),
        (256, 128, 64, 8, 3),
        (128, 256, 64, 8, 3),
        (256, 256, 64, 16, 3),
    )
]

_BEST = {}


def _reference(x, Wq, scale):
    q = torch.stack((Wq & 15, Wq >> 4), dim=-1).reshape(N, K).float() - 8.0
    w = (q.view(N, K // 32, 32) * scale.float()[:, :, None]).reshape(N, K)
    return x.float() @ w.t()


def _tune(x, Wq, scale):
    """Returns (fastest correct candidate or None, reference result)."""
    ref = _reference(x, Wq, scale)
    limit = 2e-3 * ref.norm().item()
    good = []
    for fn in _CANDIDATES:
        try:
            y = fn(x, Wq, scale)
            if (y.float() - ref).norm().item() <= limit:
                good.append(fn)
        except Exception:
            continue  # this configuration does not compile or fit on this GPU

    best = {}
    for _ in range(3):
        for i, fn in enumerate(good):
            times = []
            for _ in range(15):
                torch.cuda.synchronize(x.device)
                t0 = time.perf_counter()
                fn(x, Wq, scale)
                torch.cuda.synchronize(x.device)
                times.append(time.perf_counter() - t0)
            times.sort()
            median = times[len(times) // 2]
            best[i] = min(best.get(i, float("inf")), median)
    if not best:
        return None, ref
    return good[min(best, key=best.get)], ref


def q4_linear(x, Wq, scale):
    """x: fp16 [2048, 4096], Wq: uint8 [4096, 2048], scale: fp16 [4096, 128]
    -> y: fp16 [2048, 4096]"""
    fn = _BEST.get(x.device)
    if fn is None:
        fn, ref = _tune(x, Wq, scale)
        if fn is None:
            return ref.to(torch.float16)
        _BEST[x.device] = fn
    return fn(x, Wq, scale)
