"""lora_linear: y = x @ W.T + s * ((x @ A.T) @ B.T), fp16 in/out, fp32 accumulation.

Two Triton kernels:
  1. _down_kernel: p = x @ A.T                 [8192, 16], a streaming read of x
  2. _main_kernel: y = s * (p @ B.T) + x @ W.T  The LoRA term initialises the
     accumulator, so it needs no second accumulator and no extra pass over y.

The first call times a few tile configurations per kernel on the actual GPU and
keeps the fastest. Later calls launch the chosen configurations directly.
This file has not been executed by its author: speed and accuracy are unmeasured.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _down_kernel(
    x_ptr, a_ptr, p_ptr,
    K: tl.constexpr, R: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    ks = tl.arange(0, BK)
    rs = tl.arange(0, R)

    x_ptrs = x_ptr + rows[:, None] * K + ks[None, :]
    a_ptrs = a_ptr + rs[None, :] * K + ks[:, None]

    acc = tl.zeros((BM, R), dtype=tl.float32)
    for _ in range(0, K // BK):
        xt = tl.load(x_ptrs)
        at = tl.load(a_ptrs)
        acc = tl.dot(xt, at, acc, out_dtype=tl.float32)
        x_ptrs += BK
        a_ptrs += BK

    tl.store(p_ptr + rows[:, None] * R + rs[None, :], acc.to(tl.float16))


@triton.jit
def _main_kernel(
    x_ptr, w_ptr, p_ptr, b_ptr, y_ptr, s,
    N: tl.constexpr, K: tl.constexpr, R: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    # N-fast order: a wave of programs shares a few row blocks of x and all of W,
    # and walks K roughly in step, so most reads hit L2.
    pid = tl.program_id(0)
    nb_n = N // BN
    pid_m = pid // nb_n
    pid_n = pid % nb_n

    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    rs = tl.arange(0, R)

    # LoRA term initialises the accumulator.
    pt = tl.load(p_ptr + rows[:, None] * R + rs[None, :])
    bt = tl.load(b_ptr + cols[None, :] * R + rs[:, None])
    acc = tl.dot(pt, bt, out_dtype=tl.float32)
    acc = acc * s

    x_ptrs = x_ptr + rows[:, None] * K + ks[None, :]
    w_ptrs = w_ptr + cols[None, :] * K + ks[:, None]
    for _ in range(0, K // BK):
        xt = tl.load(x_ptrs)
        wt = tl.load(w_ptrs)
        acc = tl.dot(xt, wt, acc, out_dtype=tl.float32)
        x_ptrs += BK
        w_ptrs += BK

    tl.store(y_ptr + rows[:, None] * N + cols[None, :], acc.to(tl.float16))


# (BM, BK, num_warps, num_stages)
_DOWN_CFGS = [
    (32, 128, 4, 3),
    (32, 128, 4, 4),
    (32, 256, 4, 3),
    (16, 128, 4, 4),
    (16, 256, 4, 3),
    (64, 64, 4, 4),
    (64, 128, 4, 3),
    (64, 128, 4, 4),
]

# (BM, BN, BK, num_warps, num_stages); those that do not fit the GPU are skipped.
_MAIN_CFGS = [
    (128, 256, 64, 8, 3),
    (128, 256, 64, 8, 4),
    (128, 256, 64, 8, 5),
    (128, 256, 32, 8, 4),
    (128, 256, 32, 8, 6),
    (128, 256, 128, 8, 3),
    (256, 128, 64, 8, 3),
    (256, 128, 64, 8, 4),
    (256, 128, 64, 8, 5),
    (256, 128, 32, 8, 4),
    (256, 128, 32, 8, 6),
    (128, 128, 64, 4, 3),
    (128, 128, 32, 4, 4),
    (128, 128, 64, 8, 4),
]

_best = {}


def _run_down(cfg, x, A, p):
    BM, BK, warps, stages = cfg
    M, K = x.shape
    _down_kernel[(M // BM,)](
        x, A, p,
        K=K, R=A.shape[0], BM=BM, BK=BK,
        num_warps=warps, num_stages=stages,
    )


def _run_main(cfg, x, W, p, B, y, s):
    BM, BN, BK, warps, stages = cfg
    M, K = x.shape
    N = W.shape[0]
    _main_kernel[((M // BM) * (N // BN),)](
        x, W, p, B, y, s,
        N=N, K=K, R=B.shape[1], BM=BM, BN=BN, BK=BK,
        num_warps=warps, num_stages=stages,
    )


def _pick(run, cfgs, args, reps=10):
    best_cfg, best_t, last_err = None, float("inf"), None
    for cfg in cfgs:
        try:
            for _ in range(3):
                run(cfg, *args)
            torch.cuda.synchronize()
            marks = [torch.cuda.Event(enable_timing=True) for _ in range(reps + 1)]
            marks[0].record()
            for i in range(reps):
                run(cfg, *args)
                marks[i + 1].record()
            torch.cuda.synchronize()
            times = sorted(marks[i].elapsed_time(marks[i + 1]) for i in range(reps))
            t = times[reps // 2]
        except Exception as e:  # e.g. not enough shared memory on this GPU
            last_err = e
            continue
        if t < best_t:
            best_cfg, best_t = cfg, t
    if best_cfg is None:
        raise RuntimeError("no kernel configuration could run on this GPU") from last_err
    return best_cfg


@torch.no_grad()
def lora_linear(x, W, A, B, s):
    M, K = x.shape
    N = W.shape[0]
    R = A.shape[0]
    s = float(s)

    p = torch.empty((M, R), dtype=torch.float16, device=x.device)
    y = torch.empty((M, N), dtype=torch.float16, device=x.device)

    key = (x.device, M, N, K, R)
    cfgs = _best.get(key)
    if cfgs is None:
        down = _pick(_run_down, _DOWN_CFGS, (x, A, p))
        _run_down(down, x, A, p)
        main = _pick(_run_main, _MAIN_CFGS, (x, W, p, B, y, s))
        cfgs = _best[key] = (down, main)

    _run_down(cfgs[0], x, A, p)
    _run_main(cfgs[1], x, W, p, B, y, s)
    return y


if __name__ == "__main__":
    torch.manual_seed(0)
    kw = dict(device="cuda", dtype=torch.float16)
    x = torch.randn(8192, 4096, **kw)
    W = torch.randn(4096, 4096, **kw) * 0.02
    A = torch.randn(16, 4096, **kw) * 0.02
    B = torch.randn(4096, 16, **kw) * 0.02
    s = 2.0

    y = lora_linear(x, W, A, B, s)
    xf = x.float()
    ref = xf @ W.float().T + s * ((xf @ A.float().T) @ B.float().T)
    print("rel L2 error:", ((y.float() - ref).norm() / ref.norm()).item())
    print("configs:", _best)

    for _ in range(20):
        lora_linear(x, W, A, B, s)
    torch.cuda.synchronize()
    n = 100
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(n):
        lora_linear(x, W, A, B, s)
    t1.record()
    torch.cuda.synchronize()
    print("ms per call:", t0.elapsed_time(t1) / n)
