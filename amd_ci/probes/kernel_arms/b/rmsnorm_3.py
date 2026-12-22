"""Fused RMSNorm forward + backward in Triton.

y  = x * r * w,                 r = 1 / sqrt(mean(x^2, -1) + eps)
dx = r*w*dy - x*r^3/N * g,      g = sum_j(x*w*dy)
dw = sum_rows(x * r * dy)

Design:
  * One kernel does everything. Each row of x and dy is read from memory once,
    kept in registers for the two row reductions, then y and dx are written.
  * Two rows are processed per loop step, sharing the registers of w and of the
    dw accumulator. All four row sums go through a single tuple reduction.
  * A fixed number of programs per SM stride cyclically over the rows, so dw
    needs only one small partial row per program. A tiny second kernel sums them.

Not run or timed when written: PROGS_PER_SM and NUM_WARPS are the tuning knobs.
"""
from functools import lru_cache

import torch
import triton
import triton.language as tl

PROGS_PER_SM = 2
NUM_WARPS = 8


@triton.jit
def _add4(a0, b0, c0, d0, a1, b1, c1, d1):
    return a0 + a1, b0 + b1, c0 + c1, d0 + d1


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr, dy_ptr, w_ptr, y_ptr, dx_ptr, part_ptr,
    eps, inv_n, n_pairs, n_prog,
    N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([N], dtype=tl.float32)

    for i in range(pid, n_pairs, n_prog):
        o0 = i * (2 * N) + cols
        o1 = o0 + N

        xa = tl.load(x_ptr + o0).to(tl.float32)
        ga = tl.load(dy_ptr + o0).to(tl.float32)
        xb = tl.load(x_ptr + o1).to(tl.float32)
        gb = tl.load(dy_ptr + o1).to(tl.float32)

        sa, ta, sb, tb = tl.reduce(
            (xa * xa, (xa * w) * ga, xb * xb, (xb * w) * gb),
            axis=0,
            combine_fn=_add4,
        )

        ra = 1.0 / tl.sqrt(sa * inv_n + eps)
        rb = 1.0 / tl.sqrt(sb * inv_n + eps)
        ca = ra * ra * ta * inv_n
        cb = rb * rb * tb * inv_n

        # Row a
        xra = xa * ra
        tl.store(y_ptr + o0, (xra * w).to(tl.float16))
        tl.store(dx_ptr + o0, (ga * (w * ra) - xra * ca).to(tl.float16))
        acc += xra * ga

        # Row b
        xrb = xb * rb
        tl.store(y_ptr + o1, (xrb * w).to(tl.float16))
        tl.store(dx_ptr + o1, (gb * (w * rb) - xrb * cb).to(tl.float16))
        acc += xrb * gb

    tl.store(part_ptr + pid * N + cols, acc)


@triton.jit
def _dw_reduce_kernel(
    part_ptr, dw_ptr, n_prog,
    N: tl.constexpr, PB: tl.constexpr, CB: tl.constexpr,
):
    col = tl.program_id(0) * CB + tl.arange(0, CB)
    p = tl.arange(0, PB)
    mask = (p[:, None] < n_prog) & (col[None, :] < N)
    v = tl.load(part_ptr + p[:, None] * N + col[None, :], mask=mask, other=0.0)
    tl.store(dw_ptr + col, tl.sum(v, axis=0))


@lru_cache(maxsize=None)
def _num_sms(device_index):
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _next_pow2(v):
    return 1 << (v - 1).bit_length()


def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    assert M % 2 == 0 and N >= 16 and (N & (N - 1)) == 0

    n_pairs = M // 2
    n_prog = min(PROGS_PER_SM * _num_sms(x.device.index), n_pairs)

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.empty(N, dtype=torch.float32, device=x.device)
    part = torch.empty((n_prog, N), dtype=torch.float32, device=x.device)

    _rmsnorm_fwd_bwd_kernel[(n_prog,)](
        x, dy, w, y, dx, part,
        float(eps), 1.0 / N, n_pairs, n_prog,
        N=N,
        num_warps=NUM_WARPS, num_stages=1,
    )

    CB = 16
    _dw_reduce_kernel[(N // CB,)](
        part, dw, n_prog,
        N=N, PB=_next_pow2(n_prog), CB=CB,
        num_warps=8, num_stages=1,
    )
    return y, dx, dw
