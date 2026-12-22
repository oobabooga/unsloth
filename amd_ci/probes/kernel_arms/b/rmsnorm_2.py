"""RMSNorm forward + backward in a single fused Triton kernel.

Note: written without access to a GPU, so it has not been run or timed. ROWS and
num_warps are reasoned defaults, not measured optima; sweep them on the target.

Math (N = columns):
    r  = 1 / sqrt(mean(x^2) + eps)
    y  = x * r * w
    g  = dy * w
    dx = r * (g - x * r^2 * sum(x * g) / N)
    dw = sum over rows of (x * dy * r)

Design: the work is bound by DRAM bandwidth, so x and dy are each read once and
y and dx are each written once. A program keeps one entire row in registers,
reduces it to two scalars, then emits both outputs without reloading. dw is
accumulated in registers over ROWS rows and merged with one relaxed atomic add
per column per program.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, dw_ptr,
    eps,
    M,
    N: tl.constexpr,
    ROWS: tl.constexpr,
):
    first = tl.program_id(0) * ROWS
    last = tl.minimum(first + ROWS, M)

    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    dw_acc = tl.zeros([N], dtype=tl.float32)

    for row in range(first, last):
        offs = row * N + cols
        x = tl.load(x_ptr + offs, eviction_policy="evict_first").to(tl.float32)
        dy = tl.load(dy_ptr + offs, eviction_policy="evict_first").to(tl.float32)

        g = dy * w
        sum_xx = tl.sum(x * x, axis=0)
        sum_xg = tl.sum(x * g, axis=0)

        r = 1.0 / tl.sqrt(sum_xx / N + eps)
        c = r * r * sum_xg / N

        y = x * w * r
        dx = (g - x * c) * r
        dw_acc += x * dy * r

        tl.store(y_ptr + offs, y.to(tl.float16))
        tl.store(dx_ptr + offs, dx.to(tl.float16))

    tl.atomic_add(dw_ptr + cols, dw_acc, sem="relaxed")


_ROWS = 8        # rows per program: fewer dw atomics vs better load balance
_NUM_WARPS = 8   # 256 threads, 16 columns of the row per thread


def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    assert N & (N - 1) == 0, "the number of columns must be a power of two"

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.zeros(N, dtype=torch.float32, device=x.device)

    grid = ((M + _ROWS - 1) // _ROWS,)
    _rmsnorm_fwd_bwd_kernel[grid](
        x, w, dy, y, dx, dw,
        float(eps),
        M,
        N=N,
        ROWS=_ROWS,
        num_warps=_NUM_WARPS,
    )
    return y, dx, dw
