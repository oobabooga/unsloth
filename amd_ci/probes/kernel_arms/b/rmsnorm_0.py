"""
RMSNorm forward + backward in one pass over the data (Triton).

  r  = 1/sqrt(mean(x^2) + eps)
  y  = x * r * w
  dx = r*w*dy - x * r^3 * sum(x*w*dy) / N
  dw = sum_rows(x * r * dy)

Each program keeps a whole row of x and dy in registers, so x and dy are read once and
y and dx written once. dw is accumulated in registers over all rows of a program, written
as one partial per program, and a small second kernel sums the partials.

The first call for a given shape/device compiles and times a few configurations (programs
per SM, warps, holding or reloading w) and caches the fastest, so it is slow: warm up first.
This file has not been run or timed by its author.
"""
import statistics
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, part_ptr,
    eps, M, P,
    N: tl.constexpr,
    RELOAD_W: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    acc = tl.zeros([N], dtype=tl.float32)
    if RELOAD_W == 0:
        w_held = tl.load(w_ptr + cols).to(tl.float32)

    for row in range(pid, M, P):
        off = row * N + cols
        x = tl.load(x_ptr + off).to(tl.float32)
        dy = tl.load(dy_ptr + off).to(tl.float32)
        if RELOAD_W == 0:
            w = w_held
        else:
            w = tl.load(w_ptr + cols).to(tl.float32)

        t = x * dy
        sxx, dot = tl.reduce((x * x, t * w), 0, _add2)

        r = 1.0 / tl.sqrt(sxx / N + eps)
        c = r * r * r * (dot / N)

        rw = w * r
        tl.store(y_ptr + off, (x * rw).to(tl.float16))
        tl.store(dx_ptr + off, (dy * rw - x * c).to(tl.float16))
        acc += t * r

    tl.store(part_ptr + pid * N + cols, acc)


@triton.jit
def _sum_partials_kernel(
    part_ptr, dw_ptr,
    N: tl.constexpr,
    P: tl.constexpr,
    BC: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BC + tl.arange(0, BC)
    acc = tl.zeros([BR, BC], dtype=tl.float32)
    for start in tl.static_range(0, P, BR):
        rows = start + tl.arange(0, BR)
        ptrs = part_ptr + rows[:, None] * N + cols[None, :]
        acc += tl.load(ptrs, mask=rows[:, None] < P, other=0.0)
    tl.store(dw_ptr + cols, tl.sum(acc, axis=0))


_BC = 32
_BR = 128

# (programs per SM, num_warps, reload w for every row)
_CANDIDATES = [
    (k, warps, reload_w)
    for warps, reload_w in ((8, 0), (8, 1), (4, 0), (16, 0))
    for k in (2, 3, 4)
]

_best = {}


def _run(x, w, dy, eps, M, N, P, warps, reload_w):
    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    part = torch.empty((P, N), dtype=torch.float32, device=x.device)
    _rmsnorm_fwd_bwd_kernel[(P,)](
        x, w, dy, y, dx, part, eps, M, P,
        N=N, RELOAD_W=reload_w, num_warps=warps,
    )
    # Allocated after the main launch so the host work overlaps the GPU work.
    dw = torch.empty((N,), dtype=torch.float32, device=x.device)
    _sum_partials_kernel[(N // _BC,)](
        part, dw, N=N, P=P, BC=_BC, BR=_BR, num_warps=8,
    )
    return y, dx, dw


def _tune(x, w, dy, eps, M, N):
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    configs = []
    for k, warps, reload_w in _CANDIDATES:
        cfg = (min(M, k * sms), warps, reload_w)
        if cfg not in configs:
            configs.append(cfg)

    # Compile and warm everything before timing.
    for cfg in configs:
        for _ in range(2):
            _run(x, w, dy, eps, M, N, *cfg)
    torch.cuda.synchronize(x.device)

    times = {cfg: [] for cfg in configs}
    for _ in range(15):  # interleaved rounds, so drift hits all configs alike
        for cfg in configs:
            torch.cuda.synchronize(x.device)
            t0 = time.perf_counter()
            _run(x, w, dy, eps, M, N, *cfg)
            torch.cuda.synchronize(x.device)
            times[cfg].append(time.perf_counter() - t0)
    return min(configs, key=lambda c: statistics.median(times[c]))


def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    key = (x.device, M, N)
    cfg = _best.get(key)
    if cfg is None:
        assert N % _BC == 0 and (N & (N - 1)) == 0, "N must be a power of two >= 32"
        assert x.is_contiguous() and dy.is_contiguous() and w.is_contiguous()
        cfg = _best[key] = _tune(x, w, dy, eps, M, N)
    return _run(x, w, dy, eps, M, N, *cfg)
