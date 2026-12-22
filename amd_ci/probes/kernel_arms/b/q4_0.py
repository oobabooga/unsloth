"""q4_linear: y = x @ W.T with W stored as 4-bit values plus one scale per 32 columns.

Design: a Triton kernel expands W to float16 in a reused scratch buffer (on every
call, nothing about W is cached), then a float16 GEMM runs on tensor cores.
The first call times several GEMM back ends (Triton matmul configs and cuBLAS through
torch.mm, whole or in row chunks that keep the expanded W in L2), checks each one
against a float32 reference, and keeps the fastest. Later calls go straight to it.

Written without access to a GPU: no speed has been measured, hence the self-tuning.
"""
import time

import torch
import triton
import triton.language as tl

M, N, K = 2048, 4096, 4096
KB = K // 2          # packed bytes per row
GROUP = 32           # columns per scale
NS = K // GROUP      # scales per row
DEQ_G = 256          # scale groups handled by one dequant program


@triton.jit
def _dequant_kernel(Wq, S, Out, G: tl.constexpr):
    # Everything is contiguous, so work on flat groups: 1 scale <-> 16 bytes <-> 32 values.
    # The two float16 values of a byte are written as one 32-bit word.
    base = tl.program_id(0) * G
    g = base + tl.arange(0, G)
    off = g[:, None] * 16 + tl.arange(0, 16)[None, :]
    s = tl.load(S + g).to(tl.float32)[:, None]
    b = tl.load(Wq + off).to(tl.int32)
    lo = (((b & 15) - 8).to(tl.float32) * s).to(tl.float16)
    hi = ((((b >> 4) & 15) - 8).to(tl.float32) * s).to(tl.float16)
    lo_i = lo.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    hi_i = hi.to(tl.int16, bitcast=True).to(tl.int32) << 16
    tl.store(Out + off, lo_i | hi_i)


@triton.jit
def _matmul_kernel(X, W, Y,
                   NN: tl.constexpr, KK: tl.constexpr, LDY: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GM: tl.constexpr):
    # All sizes are multiples of the block sizes: no masks needed.
    pid = tl.program_id(0)
    per_group = GM * (NN // BN)
    r = pid % per_group
    pid_m = (pid // per_group) * GM + r % GM
    pid_n = r // GM

    om = pid_m * BM + tl.arange(0, BM)
    on = pid_n * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)
    xp = X + om[:, None] * KK + ok[None, :]
    wp = W + ok[:, None] + on[None, :] * KK

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, KK // BK):
        a = tl.load(xp)
        b = tl.load(wp)
        acc = tl.dot(a, b, acc)
        xp += BK
        wp += BK
    tl.store(Y + om[:, None] * LDY + on[None, :], acc.to(tl.float16))


def _dequant(Wq, scale, out_i32, rows):
    _dequant_kernel[(rows * NS // DEQ_G,)](
        Wq, scale, out_i32, G=DEQ_G, num_warps=4)


def _gemm_cublas(x, w, y, n, cfg):
    torch.mm(x, w.t(), out=y)


def _gemm_triton(x, w, y, n, cfg):
    bm, bn, bk, warps, stages = cfg
    _matmul_kernel[((M // bm) * (n // bn),)](
        x, w, y, NN=n, KK=K, LDY=N, BM=bm, BN=bn, BK=bk, GM=8,
        num_warps=warps, num_stages=stages)


# (BM, BN, BK, num_warps, num_stages)
_TRITON_CFGS = [
    (128, 128, 64, 4, 3),
    (128, 128, 64, 4, 4),
    (128, 128, 32, 4, 4),
    (128, 128, 64, 8, 4),
    (128, 256, 32, 8, 3),
    (256, 128, 32, 8, 4),
    (256, 128, 64, 8, 3),
    (256, 128, 64, 8, 4),
    (128, 256, 64, 8, 3),
]

_DEFAULT_PLAN = (_gemm_cublas, None, 1)
_scratch = {}
_plans = {}


def _buffers(device):
    buf = _scratch.get(device)
    if buf is None:
        w = torch.empty((N, K), dtype=torch.float16, device=device)
        buf = _scratch[device] = (w, w.view(torch.int32))
    return buf


def _run(plan, x, Wq, scale):
    gemm, cfg, chunks = plan
    w, w_i32 = _buffers(x.device)
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    if chunks == 1:
        _dequant(Wq, scale, w_i32, N)
        gemm(x, w, y, N, cfg)
        return y
    n = N // chunks
    wc, wc_i32 = w[:n], w_i32[:n]
    for i in range(0, N, n):
        _dequant(Wq[i:i + n], scale[i:i + n], wc_i32, n)
        gemm(x, wc, y[:, i:i + n], n, cfg)
    return y


def _reference(x, Wq, scale):
    nib = torch.stack((Wq & 15, Wq >> 4), dim=-1).view(N, K).float() - 8.0
    W = nib * scale.float().repeat_interleave(GROUP, dim=1)
    return x.float() @ W.t()


def _time_plan(plan, x, Wq, scale, iters):
    dev = x.device
    for _ in range(3):
        _run(plan, x, Wq, scale)
    torch.cuda.synchronize(dev)
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        _run(plan, x, Wq, scale)
        torch.cuda.synchronize(dev)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2]


def _tune(x, Wq, scale):
    ref = _reference(x, Wq, scale)
    ref_norm = ref.norm().clamp_min(1e-30)
    results = []

    def consider(plan):
        try:
            y = _run(plan, x, Wq, scale)
            err = ((y.float() - ref).norm() / ref_norm).item()
            if not err < 3e-3:
                return
            results.append((_time_plan(plan, x, Wq, scale, 15), len(results), plan))
        except Exception:
            # For example, a config that needs more shared memory than this GPU has.
            return

    for chunks in (1, 2, 4):
        consider((_gemm_cublas, None, chunks))
    for cfg in _TRITON_CFGS:
        consider((_gemm_triton, cfg, 1))

    tri = sorted(r for r in results if r[2][0] is _gemm_triton)
    for _, _, (gemm, cfg, _) in tri[:2]:
        for chunks in (2, 4):
            consider((gemm, cfg, chunks))

    if not results:
        return _DEFAULT_PLAN

    # Re-time the finalists in alternating rounds to reduce noise.
    finalists = [r[2] for r in sorted(results)[:4]]
    best = [float("inf")] * len(finalists)
    for _ in range(3):
        for i, plan in enumerate(finalists):
            best[i] = min(best[i], _time_plan(plan, x, Wq, scale, 25))
    return finalists[best.index(min(best))]


@torch.no_grad()
def q4_linear(x, Wq, scale):
    plan = _plans.get(x.device)
    if plan is None:
        plan = _plans[x.device] = _tune(x, Wq, scale)
    return _run(plan, x, Wq, scale)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(M, K, device="cuda", dtype=torch.float16)
    Wq = torch.randint(0, 256, (N, KB), device="cuda", dtype=torch.uint8)
    scale = (torch.rand(N, NS, device="cuda") * 0.02 + 0.001).half()
    y = q4_linear(x, Wq, scale)
    ref = _reference(x, Wq, scale)
    print("rel L2 error:", ((y.float() - ref).norm() / ref.norm()).item())
    gemm, cfg, chunks = _plans[x.device]
    print("plan:", gemm.__name__, cfg, "chunks:", chunks)
    print("median ms:", _time_plan(_plans[x.device], x, Wq, scale, 100) * 1e3)
