"""
lora_linear(x, W, A, B, s):  y = x @ W.T + s * ((x @ A.T) @ B.T)      (all float16)

Design
  1. x @ W.T + s*(x @ A.T) @ B.T == x @ (W + s * B @ A).T, so a small Triton kernel folds the
     rank-16 update into a scratch copy of W (inputs are never modified, nothing is cached
     between calls), leaving one plain GEMM.
  2. A Triton GEMM (fp16 inputs, fp32 accumulation) computes y. The first call times several
     tile shapes / pipelining depths / load paths (async copy, TMA, warp specialization) on the
     GPU in use, rejects any that fail to compile or are inaccurate, and keeps the fastest.
  3. If the tile count does not divide evenly over the SMs, the tuner also tries running the
     left-over tiles as smaller sub-tiles, so that the last round does not leave SMs idle.

The first call is slow (compilation + tuning): make it part of the warm-up.
This file was written without access to a GPU: it has not been run or timed by its author.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _merge_kernel(
    w_ptr, a_ptr, b_ptr, out_ptr, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    # out[N, K] = W[N, K] + s * B[N, R] @ A[R, K]
    pid = tl.program_id(0)
    NUM_K: tl.constexpr = K // BLOCK_K
    offs_n = (pid // NUM_K) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = (pid % NUM_K) * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_r = tl.arange(0, R)

    b = tl.load(b_ptr + offs_n[:, None] * R + offs_r[None, :])
    a = tl.load(a_ptr + offs_r[:, None] * K + offs_k[None, :])
    delta = tl.dot(b, a)

    offs_w = offs_n[:, None] * K + offs_k[None, :]
    w = tl.load(w_ptr + offs_w).to(tl.float32)
    tl.store(out_ptr + offs_w, (w + s * delta).to(tl.float16))


@triton.jit
def _gemm_kernel(
    x_ptr, w_ptr, y_ptr, start,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    TILE_M: tl.constexpr, TILE_N: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr, USE_TMA: tl.constexpr, WARP_SPEC: tl.constexpr,
):
    # y[M, N] = x[M, K] @ w[N, K].T
    # Work is numbered in TILE_M x TILE_N tiles; each program handles one BLOCK_M x BLOCK_N part.
    SUB_N: tl.constexpr = TILE_N // BLOCK_N
    SUBS: tl.constexpr = (TILE_M // BLOCK_M) * SUB_N
    GROUP_TILES: tl.constexpr = GROUP_M * (N // TILE_N)
    STEPS: tl.constexpr = K // BLOCK_K

    pid = tl.program_id(0)
    tile = start + pid // SUBS
    sub = pid % SUBS
    group = tile // GROUP_TILES
    in_group = tile % GROUP_TILES
    m0 = (group * GROUP_M + in_group % GROUP_M) * TILE_M + (sub // SUB_N) * BLOCK_M
    n0 = (in_group // GROUP_M) * TILE_N + (sub % SUB_N) * BLOCK_N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    if USE_TMA:
        x_desc = tl.make_tensor_descriptor(
            x_ptr, shape=[M, K], strides=[K, 1], block_shape=[BLOCK_M, BLOCK_K])
        w_desc = tl.make_tensor_descriptor(
            w_ptr, shape=[N, K], strides=[K, 1], block_shape=[BLOCK_N, BLOCK_K])
        y_desc = tl.make_tensor_descriptor(
            y_ptr, shape=[M, N], strides=[N, 1], block_shape=[BLOCK_M, BLOCK_N])
        if WARP_SPEC:
            for k in tl.range(0, STEPS, warp_specialize=True):
                xt = x_desc.load([m0, k * BLOCK_K])
                wt = w_desc.load([n0, k * BLOCK_K])
                acc = tl.dot(xt, tl.trans(wt), acc)
        else:
            for k in range(0, STEPS):
                xt = x_desc.load([m0, k * BLOCK_K])
                wt = w_desc.load([n0, k * BLOCK_K])
                acc = tl.dot(xt, tl.trans(wt), acc)
        y_desc.store([m0, n0], acc.to(tl.float16))
    else:
        offs_m = m0 + tl.arange(0, BLOCK_M)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        xp = x_ptr + offs_m[:, None] * K + offs_k[None, :]
        wp = w_ptr + offs_n[:, None] * K + offs_k[None, :]
        for k in range(0, STEPS):
            xt = tl.load(xp)
            wt = tl.load(wp)
            acc = tl.dot(xt, tl.trans(wt), acc)
            xp += BLOCK_K
            wp += BLOCK_K
        tl.store(y_ptr + offs_m[:, None] * N + offs_n[None, :], acc.to(tl.float16))


# ----------------------------------------------------------------------------- launchers

# (BLOCK_N, BLOCK_K, num_warps)
_MERGE_CONFIGS = [
    (128, 128, 4), (64, 128, 4), (128, 64, 4), (128, 128, 8), (64, 256, 4), (128, 256, 8),
]


def _gemm_configs(cc_major):
    # (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages, USE_TMA, WARP_SPEC)
    cfgs = [
        (128, 256, 64, 8, 8, 3, False, False),
        (128, 256, 64, 8, 8, 4, False, False),
        (256, 128, 64, 8, 8, 4, False, False),
    ]
    if cc_major < 9 or cc_major >= 12:
        cfgs += [
            (128, 256, 32, 8, 8, 4, False, False),
            (128, 256, 32, 8, 8, 6, False, False),
            (256, 128, 32, 8, 8, 6, False, False),
            (128, 128, 64, 8, 8, 4, False, False),
            (128, 128, 64, 8, 4, 4, False, False),
            (128, 128, 32, 8, 4, 5, False, False),
            (128, 128, 32, 16, 4, 4, False, False),
        ]
    if cc_major >= 9:
        cfgs += [
            (128, 256, 64, 8, 8, 3, True, False),
            (128, 256, 64, 8, 8, 4, True, False),
            (128, 256, 64, 16, 8, 4, True, False),
            (128, 256, 128, 8, 8, 3, True, False),
            (256, 128, 64, 8, 8, 4, True, False),
        ]
    if cc_major in (10, 11):
        cfgs += [
            (256, 256, 64, 8, 8, 3, True, False),
            (128, 256, 64, 8, 8, 3, True, True),
            (128, 256, 64, 8, 8, 4, True, True),
            (128, 256, 128, 8, 8, 2, True, True),
            (256, 128, 64, 8, 8, 4, True, True),
            (256, 256, 64, 8, 8, 2, True, True),
            (256, 256, 64, 8, 8, 3, True, True),
        ]
    return cfgs


def _run_merge(cfg, W, A, B, s, out):
    bn, bk, warps = cfg
    N, K = W.shape
    _merge_kernel[((N // bn) * (K // bk),)](
        W, A, B, out, s, N, K, A.shape[0], bn, bk, num_warps=warps, num_stages=1)


def _run_gemm(segments, x, w, y):
    M, K = x.shape
    N = w.shape[0]
    for start, programs, tile_m, tile_n, cfg in segments:
        bm, bn, bk, group, warps, stages, tma, ws = cfg
        _gemm_kernel[(programs,)](
            x, w, y, start, M, N, K, tile_m, tile_n, bm, bn, bk, group, tma, ws,
            num_warps=warps, num_stages=stages)


def _whole(cfg, M, N):
    bm, bn = cfg[0], cfg[1]
    return [(0, (M // bm) * (N // bn), bm, bn, cfg)]


def _with_split_tail(cfg, M, N, num_sm):
    """Plans that run the tiles of the incomplete last round as 2 or 4 smaller tiles each."""
    bm, bn, bk, group, warps, stages, tma, ws = cfg
    total = (M // bm) * (N // bn)
    full = total // num_sm * num_sm
    rem = total - full
    if full == 0 or rem == 0:
        return []
    half = (bm, bn // 2) if bn >= bm else (bm // 2, bn)
    plans = []
    for (sm, sn), parts, tail_warps in ((half, 2, warps), ((bm // 2, bn // 2), 4, 4)):
        rounds = -(-rem * parts // num_sm)
        if rounds >= parts or sm < 64 or sn < 64:
            continue  # no idle time to win back
        tail = (sm, sn, bk, group, tail_warps, stages, tma, ws)
        plans.append([(0, full, bm, bn, cfg), (full, rem * parts, bm, bn, tail)])
    return plans


# ----------------------------------------------------------------------------- tuning

def _time_ms(fn, rounds, reps=4):
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    fn()
    fn()
    best = float("inf")
    for _ in range(rounds):
        t0.record()
        for _ in range(reps):
            fn()
        t1.record()
        torch.cuda.synchronize()
        best = min(best, t0.elapsed_time(t1) / reps)
    return best


def _rel_err(out, ref):
    ref = ref.float()
    return ((out.float() - ref).norm() / ref.norm().clamp_min(1e-30)).item()


def _pick(candidates, run, out, ref):
    """Fastest candidate that compiles, runs and matches ref; finalists are timed again."""
    good, inaccurate, last_error = [], [], None
    for cand in candidates:
        try:
            out.zero_()
            run(cand)
            torch.cuda.synchronize()
            ok = _rel_err(out, ref) < 2e-3
            (good if ok else inaccurate).append((_time_ms(lambda: run(cand), 6), cand))
        except Exception as e:  # out of resources, or a feature this Triton/GPU lacks
            last_error = e
    pool = good or inaccurate  # 'inaccurate' only if nothing passes, e.g. non-finite inputs
    if not pool:
        raise RuntimeError("no Triton configuration could be run") from last_error
    pool.sort(key=lambda t: t[0])
    finalists = [(_time_ms(lambda: run(c), 20), c) for _, c in pool[:4]]
    return min(finalists, key=lambda t: t[0])[1]


_PLANS = {}


@torch.no_grad()
def _tune(x, W, A, B, s):
    M, N = x.shape[0], W.shape[0]
    props = torch.cuda.get_device_properties(x.device)

    merged = torch.empty_like(W)
    ref = (W.float() + s * (B.float() @ A.float())).half()
    merge_cfg = _pick(
        _MERGE_CONFIGS, lambda c: _run_merge(c, W, A, B, s, merged), merged, ref)
    _run_merge(merge_cfg, W, A, B, s, merged)
    del ref

    y = torch.empty((M, N), dtype=torch.float16, device=x.device)
    ref = x @ merged.T  # accuracy check of the candidates only
    run = lambda plan: _run_gemm(plan, x, merged, y)
    best = _pick([_whole(c, M, N) for c in _gemm_configs(props.major)], run, y, ref)
    tails = _with_split_tail(best[0][4], M, N, props.multi_processor_count)
    if tails:
        best = _pick([best] + tails, run, y, ref)
    return merge_cfg, best


def lora_linear(x, W, A, B, s):
    s = float(s)
    key = (x.device, x.shape, W.shape)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = _tune(x, W, A, B, s)
    merge_cfg, segments = plan

    merged = torch.empty_like(W)
    y = torch.empty((x.shape[0], W.shape[0]), dtype=torch.float16, device=x.device)
    _run_merge(merge_cfg, W, A, B, s, merged)
    _run_gemm(segments, x, merged, y)
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    dev = "cuda"
    x = torch.randn(8192, 4096, device=dev, dtype=torch.float16)
    W = (torch.randn(4096, 4096, device=dev) * 0.02).half()
    A = (torch.randn(16, 4096, device=dev) * 0.02).half()
    B = (torch.randn(4096, 16, device=dev) * 0.02).half()
    s = 2.0
    y = lora_linear(x, W, A, B, s)
    xf = x.float()
    ref = xf @ W.float().T + s * ((xf @ A.float().T) @ B.float().T)
    print("relative L2 error:", _rel_err(y, ref))
    print("plan:", next(iter(_PLANS.values())))
    print("lora_linear ms:", _time_ms(lambda: lora_linear(x, W, A, B, s), 20))
    print("torch fp16 ms: ", _time_ms(lambda: x @ W.T + s * ((x @ A.T) @ B.T), 20))
