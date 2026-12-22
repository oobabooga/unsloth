"""q4_linear: y = x @ W.T with 4-bit W (one scale per 32 columns), fp16 in / fp16 out.

Two designs, both computing in fp16 with fp32 accumulation:
  * two-pass: a Triton kernel expands W to fp16 once, then a dense GEMM runs.
  * fused:    a Triton GEMM that unpacks W tile by tile, so W stays 4-bit in L2.
Which one wins depends on the GPU (SM count, mma.sync vs wgmma, L2 size), so the
first call compiles all candidates, checks them against the two-pass result,
times them on the actual device and keeps the fastest. Later calls go straight
to the winner. Nothing derived from the weights is cached between calls.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K = 2048, 4096, 4096
GROUP = 32  # columns per scale


@triton.jit
def _nibble_to_fp16(n):
    # 0x6400 is 1024.0 in fp16, where one ulp is 1: OR-ing the nibble into the
    # mantissa gives 1024 + n exactly and avoids the slow int->float conversion.
    return (n.to(tl.int16) | 0x6400).to(tl.float16, bitcast=True) - 1032.0


@triton.jit
def _dequant_kernel(wq_ptr, s_ptr, w_ptr, S: tl.constexpr):
    # W is contiguous, so 16 packed bytes <-> 1 scale <-> 32 outputs, flat.
    pid = tl.program_id(0)
    g = pid * S + tl.arange(0, S)
    b = tl.load(wq_ptr + g[:, None] * 16 + tl.arange(0, 16)[None, :])
    s = tl.load(s_ptr + g)
    lo = _nibble_to_fp16(b & 0xF)
    hi = _nibble_to_fp16((b >> 4) & 0xF)
    w = tl.join(lo, hi).reshape(S, 32) * s[:, None]
    tl.store(w_ptr + g[:, None] * 32 + tl.arange(0, 32)[None, :], w)


@triton.jit
def _fused_kernel(
    x_ptr, wq_ptr, s_ptr, y_ptr,
    N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    HALF: tl.constexpr = BK // 2
    NS: tl.constexpr = BK // 32
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)

    xp = x_ptr + rm[:, None] * K + tl.arange(0, BK)[None, :]
    wp = wq_ptr + rn[:, None] * (K // 2) + tl.arange(0, HALF)[None, :]
    sp = s_ptr + rn[:, None] * (K // 32) + tl.arange(0, NS)[None, :]

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K // BK):
        a = tl.load(xp)
        b = tl.load(wp)
        s = tl.load(sp)
        lo = _nibble_to_fp16(b & 0xF)
        hi = _nibble_to_fp16((b >> 4) & 0xF)
        w = tl.join(lo, hi).reshape(BN, NS, 32) * s[:, :, None]
        w = w.reshape(BN, BK)
        acc = tl.dot(a, tl.trans(w), acc)
        xp += BK
        wp += HALF
        sp += NS

    yp = y_ptr + rm[:, None] * N + rn[None, :]
    tl.store(yp, acc.to(tl.float16))


_DEQ_S = 512


def _two_pass(x, Wq, scale):
    w = torch.empty((N, K), dtype=torch.float16, device=x.device)
    _dequant_kernel[(N * K // GROUP // _DEQ_S,)](
        Wq, scale, w, S=_DEQ_S, num_warps=4
    )
    return torch.mm(x, w.t())


def _make_fused(bm, bn, bk, warps, stages):
    grid = (M // bm, N // bn)

    def run(x, Wq, scale):
        y = torch.empty((M, N), dtype=torch.float16, device=x.device)
        _fused_kernel[grid](
            x, Wq, scale, y,
            N=N, K=K, BM=bm, BN=bn, BK=bk,
            num_warps=warps, num_stages=stages,
        )
        return y

    return run


# (BM, BN, BK, num_warps, num_stages). Large BM amortises the unpacking of W;
# the different tile counts cover different SM counts.
_FUSED_CONFIGS = [
    (256, 128, 64, 8, 3),
    (256, 128, 64, 8, 4),
    (256, 128, 128, 8, 2),
    (256, 64, 64, 4, 3),
    (256, 64, 64, 8, 3),
    (256, 64, 64, 8, 4),
    (128, 256, 64, 8, 3),
    (128, 128, 64, 4, 4),
    (128, 128, 64, 8, 4),
    (128, 128, 128, 8, 3),
    (128, 64, 64, 4, 4),
]

_best = {}


def _select(x, Wq, scale):
    ref = _two_pass(x, Wq, scale).float()
    ref_norm = ref.norm().clamp_min(1e-30)

    cands = [_two_pass]
    for cfg in _FUSED_CONFIGS:
        fn = _make_fused(*cfg)
        try:
            err = ((fn(x, Wq, scale).float() - ref).norm() / ref_norm).item()
        except Exception:  # config does not fit this GPU
            continue
        if err < 2e-3:
            cands.append(fn)
    del ref

    # Rounds are interleaved over candidates so clock drift hits all alike.
    best_t = [float("inf")] * len(cands)
    reps = 10
    for rnd in range(7):
        for i, fn in enumerate(cands):
            fn(x, Wq, scale)
            torch.cuda.synchronize(x.device)
            t0 = time.perf_counter()
            for _ in range(reps):
                fn(x, Wq, scale)
            torch.cuda.synchronize(x.device)
            dt = time.perf_counter() - t0
            if rnd > 0:
                best_t[i] = min(best_t[i], dt)
    return cands[min(range(len(cands)), key=best_t.__getitem__)]


@torch.no_grad()
def q4_linear(x, Wq, scale):
    """x fp16 [2048, 4096], Wq uint8 [4096, 2048], scale fp16 [4096, 128]
    -> y fp16 [2048, 4096]."""
    fn = _best.get(x.device)
    if fn is None:
        assert x.shape == (M, K) and x.dtype == torch.float16
        assert Wq.shape == (N, K // 2) and Wq.dtype == torch.uint8
        assert scale.shape == (N, K // GROUP) and scale.dtype == torch.float16
        fn = _best[x.device] = _select(x, Wq, scale)
    return fn(x, Wq, scale)
