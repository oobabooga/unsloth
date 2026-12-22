"""RMSNorm forward + backward in one fused Triton pass.

Each program owns a contiguous chunk of rows and keeps w and its partial dw in registers.
A whole row of x and dy is held in registers too, so x and dy are read from memory once,
and y and dx are written once. Partial dw vectors are then summed by a small second kernel.

The first call on a device compiles and times a few (programs per SM, num_warps) settings
and keeps the fastest, so warm up with at least one call. This file has not been run or
timed by its author; `python file.py` checks it against the reference and prints a timing.
"""
import time

import torch
import triton
import triton.language as tl


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


@triton.jit
def _rmsnorm_kernel(x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, part_ptr, eps, P,
                    M: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    row_start = (pid * M) // P
    row_end = ((pid + 1) * M) // P

    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([N], dtype=tl.float32)

    for row in range(row_start, row_end):
        offs = row * N + cols
        x = tl.load(x_ptr + offs).to(tl.float32)
        dy = tl.load(dy_ptr + offs).to(tl.float32)
        g = dy * w

        # Both row reductions in one go: sum(x^2) and sum(x * w * dy)
        ss, sg = tl.reduce((x * x, x * g), 0, _add2)

        r = 1.0 / tl.sqrt(ss * (1.0 / N) + eps)
        c = r * r * r * sg * (1.0 / N)

        xr = x * r
        tl.store(y_ptr + offs, (xr * w).to(tl.float16))
        tl.store(dx_ptr + offs, (g * r - x * c).to(tl.float16))
        acc += xr * dy

    tl.store(part_ptr + pid * N + cols, acc)


@triton.jit
def _sum_partials_kernel(part_ptr, dw_ptr, P,
                         N: tl.constexpr, RB: tl.constexpr, CB: tl.constexpr):
    cols = tl.program_id(0) * CB + tl.arange(0, CB)
    acc = tl.zeros([CB], dtype=tl.float32)
    for start in range(0, P, RB):
        rows = start + tl.arange(0, RB)
        ptrs = part_ptr + rows[:, None] * N + cols[None, :]
        v = tl.load(ptrs, mask=rows[:, None] < P, other=0.0)
        acc += tl.sum(v, axis=0)
    tl.store(dw_ptr + cols, acc)


_CB = 32
_RB = 128
_partials = {}
_best = {}


def _run(x, w, dy, eps, P, num_warps):
    M, N = x.shape
    key = (x.device, P, N)
    part = _partials.get(key)
    if part is None:
        part = torch.empty((P, N), dtype=torch.float32, device=x.device)
        _partials[key] = part

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    _rmsnorm_kernel[(P,)](x, w, dy, y, dx, part, eps, P, M=M, N=N,
                          num_warps=num_warps)
    dw = torch.empty((N,), dtype=torch.float32, device=x.device)
    _sum_partials_kernel[(N // _CB,)](part, dw, P, N=N, RB=_RB, CB=_CB,
                                      num_warps=8)
    return y, dx, dw


def _tune(x, w, dy, eps):
    M, N = x.shape
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    configs = []
    for num_warps in (4, 8, 16):
        for per_sm in (1, 2, 3, 4, 6):
            cfg = (min(M, sms * per_sm), num_warps)
            if cfg not in configs:
                configs.append(cfg)

    for cfg in configs:  # compile and touch memory before timing anything
        _run(x, w, dy, eps, *cfg)
    torch.cuda.synchronize(x.device)

    best_time = {cfg: float("inf") for cfg in configs}
    for _ in range(12):  # interleaved rounds, minimum per setting
        for cfg in configs:
            torch.cuda.synchronize(x.device)
            t0 = time.perf_counter()
            for _ in range(3):
                _run(x, w, dy, eps, *cfg)
            torch.cuda.synchronize(x.device)
            best_time[cfg] = min(best_time[cfg], time.perf_counter() - t0)

    best = min(configs, key=best_time.get)
    for key in list(_partials):  # free the buffers of the losing settings
        if key[0] == x.device and key[2] == N and key[1] != best[0]:
            del _partials[key]
    return best


def rmsnorm_fwd_bwd(x, w, dy, eps):
    key = (x.device, x.shape)
    cfg = _best.get(key)
    if cfg is None:
        cfg = _best[key] = _tune(x, w, dy, eps)
    return _run(x, w, dy, eps, cfg[0], cfg[1])


def _reference(x, w, dy, eps):
    x, w, dy = x.float(), w.float(), dy.float()
    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    y = x * r * w
    g = dy * w
    dx = g * r - x * (r ** 3) * (x * g).mean(-1, keepdim=True)
    dw = (x * r * dy).sum(0)
    return y, dx, dw


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    dy = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    w = torch.randn(4096, device="cuda", dtype=torch.float16)
    eps = 1e-6

    out = rmsnorm_fwd_bwd(x, w, dy, eps)
    ref = _reference(x, w, dy, eps)
    for name, a, b in zip(("y", "dx", "dw"), out, ref):
        err = ((a.float() - b).norm() / b.norm()).item()
        print(f"{name}: rel L2 error {err:.2e} {'ok' if err < 5e-3 else 'FAIL'}")
    del out, ref

    times = []
    for _ in range(50):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        rmsnorm_fwd_bwd(x, w, dy, eps)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    print("setting (programs, num_warps):", next(iter(_best.values())))
    print(f"median {times[len(times) // 2] * 1e6:.1f} us, min {times[0] * 1e6:.1f} us")
