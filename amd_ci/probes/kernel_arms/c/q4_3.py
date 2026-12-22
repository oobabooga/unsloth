"""q4_linear: y = x @ dequant(Wq, scale).T with Triton kernels.

x [2048, 4096] f16, Wq [4096, 2048] u8 (two nibbles per byte, low = even column),
scale [4096, 128] f16 (one per 32 columns) -> y [2048, 4096] f16.

Two designs, both all-Triton:
  * fused:     4-bit tiles are unpacked inside the matmul loop (W traffic is 4x smaller);
  * two-phase: W is unpacked to f16 by one kernel, then multiplied by a plain matmul kernel.
Which design and tile size wins depends on the GPU (SM count, L2, bandwidth, MMA generation), so
the FIRST call on each device compiles all candidates, checks them against the float32 reference,
times them, and keeps the fastest. That call is slow (about a dozen compiles); later calls go
straight to the winner. Nothing derived from the inputs is cached between calls.

This file has not been run on a GPU by its author: speed and accuracy are for you to measure.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K, GROUP = 2048, 4096, 4096, 32


@triton.jit
def _unpack(q, s, BN: tl.constexpr, BK: tl.constexpr):
    # q: [BN, BK/2] bytes, s: [BN, BK/32] scales.
    # Put each nibble n in the mantissa of an f16 with exponent 2^4: the value is exactly 16 + n.
    # This avoids int->float conversions, which run at a reduced rate.
    b = q.to(tl.int16)
    lo = (((b & 15) << 6) | 0x4C00).to(tl.float16, bitcast=True)
    hi = (((b & 240) << 2) | 0x4C00).to(tl.float16, bitcast=True)
    v = tl.reshape(tl.join(lo, hi), (BN, BK))
    sc = tl.broadcast_to(s[:, :, None], (BN, BK // 32, 32))
    sc = tl.reshape(sc, (BN, BK))
    return v, sc


@triton.jit
def _fused_kernel(X, WQ, S, Y,
                  W_LHS: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    xp = X + m[:, None] * 4096 + tl.arange(0, BK)[None, :]
    qp = WQ + n[:, None] * 2048 + tl.arange(0, BK // 2)[None, :]
    sp = S + n[:, None] * 128 + tl.arange(0, BK // 32)[None, :]

    if W_LHS:
        # y.T = W @ x.T: the unpacked W tile can feed the MMA from registers.
        acc = tl.zeros((BN, BM), dtype=tl.float32)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.float32)

    for _ in range(0, 4096, BK):
        x = tl.load(xp)
        q = tl.load(qp)
        s = tl.load(sp)
        v, sc = _unpack(q, s, BN, BK)
        w = v * sc - 24.0 * sc  # (16 + n - 24) * scale, one fma per element
        if W_LHS:
            acc += tl.dot(w, tl.trans(x))
        else:
            acc += tl.dot(x, tl.trans(w))
        xp += BK
        qp += BK // 2
        sp += BK // 32

    if W_LHS:
        tl.store(Y + m[None, :] * 4096 + n[:, None], acc.to(tl.float16))
    else:
        tl.store(Y + m[:, None] * 4096 + n[None, :], acc.to(tl.float16))


@triton.jit
def _dequant_kernel(WQ, S, W, BN: tl.constexpr, BK: tl.constexpr):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    c = tl.program_id(1)
    q = tl.load(WQ + n[:, None] * 2048 + c * (BK // 2) + tl.arange(0, BK // 2)[None, :])
    s = tl.load(S + n[:, None] * 128 + c * (BK // 32) + tl.arange(0, BK // 32)[None, :])
    v, sc = _unpack(q, s, BN, BK)
    w = (v - 24.0) * sc
    tl.store(W + n[:, None] * 4096 + c * BK + tl.arange(0, BK)[None, :], w)


@triton.jit
def _gemm_kernel(X, W, Y, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    xp = X + m[:, None] * 4096 + k[None, :]
    wp = W + n[:, None] * 4096 + k[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, 4096, BK):
        x = tl.load(xp)
        w = tl.load(wp)
        acc += tl.dot(x, tl.trans(w))
        xp += BK
        wp += BK
    tl.store(Y + m[:, None] * 4096 + n[None, :], acc.to(tl.float16))


def _run_fused(x, Wq, scale, cfg):
    w_lhs, bm, bn, bk, warps, stages = cfg
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    _fused_kernel[(M // bm, N // bn)](
        x, Wq, scale, y, W_LHS=w_lhs, BM=bm, BN=bn, BK=bk,
        num_warps=warps, num_stages=stages)
    return y


def _run_two_phase(x, Wq, scale, cfg):
    bm, bn, bk, warps, stages = cfg
    w = torch.empty((N, K), dtype=torch.float16, device=x.device)
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    _dequant_kernel[(N // 16, K // 512)](Wq, scale, w, BN=16, BK=512, num_warps=4)
    _gemm_kernel[(M // bm, N // bn)](
        x, w, y, BM=bm, BN=bn, BK=bk, num_warps=warps, num_stages=stages)
    return y


_CANDIDATES = [
    # fused: (W_LHS, BM, BN, BK, num_warps, num_stages)
    (_run_fused, (True, 128, 128, 32, 4, 4)),
    (_run_fused, (True, 128, 128, 64, 8, 3)),
    (_run_fused, (True, 256, 128, 32, 8, 4)),
    (_run_fused, (True, 256, 64, 32, 4, 4)),
    (_run_fused, (True, 256, 64, 64, 4, 3)),
    (_run_fused, (False, 128, 128, 64, 8, 3)),
    (_run_fused, (False, 256, 128, 64, 8, 3)),
    (_run_fused, (False, 256, 64, 64, 4, 3)),
    # two-phase: (BM, BN, BK, num_warps, num_stages)
    (_run_two_phase, (128, 128, 32, 4, 4)),
    (_run_two_phase, (128, 128, 64, 4, 3)),
    (_run_two_phase, (128, 128, 64, 8, 4)),
    (_run_two_phase, (128, 256, 64, 8, 3)),
    (_run_two_phase, (64, 256, 32, 4, 4)),
    (_run_two_phase, (128, 64, 64, 4, 4)),
]
_FALLBACK = (_run_two_phase, (128, 128, 32, 4, 4))
_best = {}


def _reference(x, Wq, scale):
    nib = torch.stack((Wq & 15, Wq >> 4), dim=-1).reshape(N, K).float() - 8.0
    w = nib * scale.float().repeat_interleave(GROUP, dim=1)
    return x.float() @ w.t()


def _median_time(fn, cfg, args, reps):
    dev = args[0].device
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        fn(*args, cfg)
        torch.cuda.synchronize(dev)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


@torch.no_grad()
def _tune(x, Wq, scale):
    args = (x, Wq, scale)
    ref = _reference(*args)
    limit = 4e-3 * ref.norm().item()
    timed = []
    for fn, cfg in _CANDIDATES:
        try:
            y = fn(*args, cfg)  # compiles
            if not (y.float() - ref).norm().item() <= limit:
                continue
            _median_time(fn, cfg, args, 3)
            timed.append((_median_time(fn, cfg, args, 11), fn, cfg))
        except Exception:  # a config this GPU / Triton version cannot build
            continue
    if not timed:
        return _FALLBACK
    timed.sort(key=lambda t: t[0])
    finals = timed[:4]
    # Interleaved finals, so clock drift does not favour one candidate.
    scores = [[] for _ in finals]
    for _ in range(5):
        for i, (_, fn, cfg) in enumerate(finals):
            scores[i].append(_median_time(fn, cfg, args, 11))
    meds = [sorted(s)[len(s) // 2] for s in scores]
    i = min(range(len(finals)), key=meds.__getitem__)
    return finals[i][1], finals[i][2]


def q4_linear(x, Wq, scale):
    best = _best.get(x.device)
    if best is None:
        assert x.shape == (M, K) and x.dtype == torch.float16
        assert Wq.shape == (N, K // 2) and Wq.dtype == torch.uint8
        assert scale.shape == (N, K // GROUP) and scale.dtype == torch.float16
        assert x.is_contiguous() and Wq.is_contiguous() and scale.is_contiguous()
        best = _best[x.device] = _tune(x, Wq, scale)
    fn, cfg = best
    return fn(x, Wq, scale, cfg)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    Wq = torch.randint(0, 256, (N, K // 2), device="cuda", dtype=torch.uint8)
    scale = (torch.rand(N, K // GROUP, device="cuda") * 0.01 + 0.001).half()
    y = q4_linear(x, Wq, scale)
    ref = _reference(x, Wq, scale)
    print("rel L2 error:", ((y.float() - ref).norm() / ref.norm()).item())
    fn, cfg = _best[x.device]
    print("selected:", fn.__name__, cfg)
    print("median ms:", _median_time(fn, cfg, (x, Wq, scale), 101) * 1e3)
