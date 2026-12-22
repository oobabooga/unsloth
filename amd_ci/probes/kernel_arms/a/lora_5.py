"""
lora_linear(x, W, A, B, s) = x @ W.T + s * ((x @ A.T) @ B.T), all float16, GPU kernels in Triton.

Method:
  1. _merge: W' = W + s * (B @ A), computed in fp32 and stored as fp16. This is one light pass
     over W, redone on every call; nothing derived from the inputs is cached.
  2. _gemm:  y = x @ W'.T, with fp16 tensor-core inputs and an fp32 accumulator.

The first call on each device compiles and times a small set of tile configurations and keeps
the fastest, so make at least one warm-up call before timing.
"""
import functools

import torch
import triton
import triton.language as tl

_M, _N, _K, _R = 8192, 4096, 4096, 16


@triton.jit
def _merge(w_ptr, a_ptr, b_ptr, o_ptr, s,
           K: tl.constexpr, R: tl.constexpr,
           BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    npk = K // BK
    pn = pid // npk
    pk = pid % npk
    on = pn * BN + tl.arange(0, BN)
    ok = pk * BK + tl.arange(0, BK)
    r = tl.arange(0, R)

    b = tl.load(b_ptr + on[:, None] * R + r[None, :])
    a = tl.load(a_ptr + r[:, None] * K + ok[None, :])
    d = tl.dot(b, a)

    offs = on[:, None] * K + ok[None, :]
    w = tl.load(w_ptr + offs).to(tl.float32)
    tl.store(o_ptr + offs, (w + s * d).to(tl.float16))


@triton.jit
def _gemm(x_ptr, w_ptr, y_ptr,
          N: tl.constexpr, K: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
          GM: tl.constexpr):
    # Grouped ordering: concurrently running programs share x and W strips in L2.
    pid = tl.program_id(0)
    npn = N // BN
    gsize = GM * npn
    gid = pid // gsize
    rem = pid % gsize
    pm = gid * GM + rem % GM
    pn = rem // GM

    om = pm * BM + tl.arange(0, BM)
    on = pn * BN + tl.arange(0, BN)
    ok = tl.arange(0, BK)

    x_ptrs = x_ptr + om[:, None] * K + ok[None, :]
    w_ptrs = w_ptr + ok[:, None] + on[None, :] * K

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, K, BK):
        a = tl.load(x_ptrs)
        b = tl.load(w_ptrs)
        acc = tl.dot(a, b, acc)
        x_ptrs += BK
        w_ptrs += BK

    tl.store(y_ptr + om[:, None] * N + on[None, :], acc.to(tl.float16))


# (BM, BN, BK, num_stages, num_warps)
_GEMM_CONFIGS = [
    (128, 256, 64, 3, 8),
    (256, 128, 64, 3, 8),
    (128, 256, 32, 4, 8),
    (256, 128, 32, 4, 8),
    (128, 256, 32, 5, 8),
    (256, 128, 32, 5, 8),
    (128, 128, 64, 3, 4),
    (128, 128, 64, 4, 4),
    (128, 128, 64, 4, 8),
    (128, 128, 32, 4, 4),
    (128, 128, 32, 5, 4),
    (256, 64, 32, 5, 4),
    (64, 256, 32, 5, 4),
    (256, 64, 64, 3, 4),
    (64, 256, 64, 3, 4),
]

# (BN, BK, num_warps)
_MERGE_CONFIGS = [
    (64, 128, 4),
    (64, 256, 4),
    (128, 128, 4),
    (128, 256, 8),
    (32, 256, 4),
    (64, 64, 2),
]


def _make_gemm(cfg, gm):
    bm, bn, bk, stages, warps = cfg
    grid = ((_M // bm) * (_N // bn),)
    return functools.partial(
        _gemm[grid], N=_N, K=_K, BM=bm, BN=bn, BK=bk, GM=gm,
        num_stages=stages, num_warps=warps)


def _make_merge(cfg):
    bn, bk, warps = cfg
    grid = ((_N // bn) * (_K // bk),)
    return functools.partial(
        _merge[grid], K=_K, R=_R, BN=bn, BK=bk,
        num_stages=2, num_warps=warps)


def _time(fn, args, reps, rounds=3):
    """Best mean GPU time (ms) over several rounds; inf if the config cannot run."""
    try:
        for _ in range(3):
            fn(*args)
        torch.cuda.synchronize()
    except Exception:
        return float("inf")
    best = float("inf")
    for _ in range(rounds):
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        for _ in range(reps):
            fn(*args)
        t1.record()
        torch.cuda.synchronize()
        best = min(best, t0.elapsed_time(t1) / reps)
    return best


def _tune(x, W, A, B, s, Wm, y):
    merge_args = (W, A, B, Wm, s)
    timed = []
    for cfg in _MERGE_CONFIGS:
        fn = _make_merge(cfg)
        timed.append((_time(fn, merge_args, 100), len(timed), fn))
    t, _, merge = min(timed)
    if t == float("inf"):
        raise RuntimeError("no merge configuration could run on this GPU")
    merge(*merge_args)

    gemm_args = (x, Wm, y)
    timed = []
    for cfg in _GEMM_CONFIGS:
        timed.append((_time(_make_gemm(cfg, 8), gemm_args, 15), cfg))
    timed.sort()
    if timed[0][0] == float("inf"):
        raise RuntimeError("no GEMM configuration could run on this GPU")

    # Refine the grouping factor for the best tile shapes.
    final = []
    for t, cfg in timed[:4]:
        if t == float("inf"):
            continue
        for gm in (2, 4, 8, 16, 32):
            fn = _make_gemm(cfg, gm)
            final.append((_time(fn, gemm_args, 30), len(final), fn))
    gemm = min(final)[2]
    return merge, gemm


_TUNED = {}


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    s = float(s)
    y = torch.empty((_M, _N), dtype=torch.float16, device=x.device)
    Wm = torch.empty((_N, _K), dtype=torch.float16, device=x.device)

    fns = _TUNED.get(x.device)
    if fns is None:
        assert tuple(x.shape) == (_M, _K) and tuple(W.shape) == (_N, _K)
        assert tuple(A.shape) == (_R, _K) and tuple(B.shape) == (_N, _R)
        assert all(t.dtype == torch.float16 and t.is_contiguous() for t in (x, W, A, B))
        fns = _TUNED[x.device] = _tune(x, W, A, B, s, Wm, y)

    merge, gemm = fns
    merge(W, A, B, Wm, s)
    gemm(x, Wm, y)
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    kw = dict(device="cuda", dtype=torch.float16)
    x = torch.randn(_M, _K, **kw)
    W = torch.randn(_N, _K, **kw) * 0.02
    A = torch.randn(_R, _K, **kw) * 0.02
    B = torch.randn(_N, _R, **kw) * 0.02
    s = 2.0

    y = lora_linear(x, W, A, B, s)
    xf = x.float()
    ref = xf @ W.float().T + s * ((xf @ A.float().T) @ B.float().T)
    err = ((y.float() - ref).norm() / ref.norm()).item()
    ms = _time(lambda: lora_linear(x, W, A, B, s), (), 50)
    print(f"relative L2 error {err:.2e}, {ms:.3f} ms per call")
    assert err < 5e-3
