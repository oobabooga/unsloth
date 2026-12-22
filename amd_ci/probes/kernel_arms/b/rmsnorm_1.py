"""RMSNorm forward + backward fused into a single Triton pass.

Each row of x and dy is read from DRAM once, kept in registers for both
reductions, then y and dx are written once. dw is accumulated in registers over
ROWS rows and merged with one relaxed atomic add per program.

With g = dy, D = x.shape[-1], s = sum(x * w * g):
    r  = 1 / sqrt(mean(x^2) + eps)
    y  = x * r * w
    dx = r * w * g - x * r^3 * s / D
    dw = sum over rows of x * r * g

The first call per (device, shape) compiles and times a few (ROWS, num_warps)
variants and keeps the fastest, so the warm-up must include at least one call.
This file has not been run or timed by its author.
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


@triton.jit
def _rmsnorm_kernel(
    x_ptr, dy_ptr, w_ptr, y_ptr, dx_ptr, dw_ptr, eps,
    D: tl.constexpr, INV_D: tl.constexpr, ROWS: tl.constexpr,
):
    base = tl.program_id(0) * ROWS
    cols = tl.arange(0, D)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)

    for i in range(0, ROWS):
        off = (base + i) * D + cols
        x = tl.load(x_ptr + off).to(tl.float32)
        g = tl.load(dy_ptr + off).to(tl.float32)
        gw = g * w

        # One joint reduction, so only one round of cross-warp synchronisation.
        ss, s = tl.reduce((x * x, x * gw), 0, _add2)

        r = 1.0 / tl.sqrt(ss * INV_D + eps)
        c = r * r * s * INV_D
        xr = x * r

        tl.store(y_ptr + off, (xr * w).to(tl.float16))
        tl.store(dx_ptr + off, (gw * r - xr * c).to(tl.float16))
        acc += xr * g

    tl.atomic_add(dw_ptr + cols, acc, sem="relaxed")


# (rows per program, num_warps)
_CONFIGS = (
    (8, 4), (16, 4), (32, 4),
    (8, 8), (16, 8), (32, 8),
    (16, 16), (32, 16),
)
_BEST = {}


def _launch(cfg, x, w, dy, eps, y, dx, dw):
    rows, warps = cfg
    n, d = x.shape
    _rmsnorm_kernel[(n // rows,)](
        x, dy, w, y, dx, dw, eps,
        D=d, INV_D=1.0 / d, ROWS=rows,
        num_warps=warps, num_stages=1,
    )


def _tune(x, w, dy, eps, y, dx, dw):
    n = x.shape[0]
    configs = [c for c in _CONFIGS if n % c[0] == 0]
    if not configs:
        raise ValueError("number of rows must be divisible by 8")

    for cfg in configs:  # compile and warm up
        _launch(cfg, x, w, dy, eps, y, dx, dw)
    torch.cuda.synchronize(x.device)

    best = {cfg: float("inf") for cfg in configs}
    reps = 10
    for _ in range(5):  # interleaved rounds, so drift hits all variants alike
        for cfg in configs:
            torch.cuda.synchronize(x.device)
            t0 = time.perf_counter()
            for _ in range(reps):
                _launch(cfg, x, w, dy, eps, y, dx, dw)
            torch.cuda.synchronize(x.device)
            best[cfg] = min(best[cfg], (time.perf_counter() - t0) / reps)
    return min(best, key=best.get)


@torch.no_grad()
def rmsnorm_fwd_bwd(x, w, dy, eps):
    eps = float(eps)
    dw = torch.zeros(x.shape[1], dtype=torch.float32, device=x.device)
    y = torch.empty_like(x)
    dx = torch.empty_like(x)

    key = (x.device, x.shape)
    cfg = _BEST.get(key)
    if cfg is None:
        cfg = _BEST[key] = _tune(x, w, dy, eps, y, dx, dw)
        dw.zero_()  # tuning launches accumulated into dw

    _launch(cfg, x, w, dy, eps, y, dx, dw)
    return y, dx, dw
