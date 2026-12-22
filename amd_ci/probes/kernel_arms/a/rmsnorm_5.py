import torch
import triton
import triton.language as tl


# Single fused pass: each program owns ROWS consecutive rows. x and dy are read
# from DRAM exactly once, kept in registers across the two row reductions, and
# y / dx are written exactly once. dw is accumulated in registers over the
# program's rows and merged with one relaxed atomic add per column.
@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    y_ptr,
    dx_ptr,
    dw_ptr,
    eps,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, D)
    inv_d: tl.constexpr = 1.0 / D

    w = tl.load(w_ptr + cols).to(tl.float32)
    dw = tl.zeros([D], dtype=tl.float32)

    for i in range(ROWS):
        base = (pid * ROWS + i) * D
        x = tl.load(x_ptr + base + cols).to(tl.float32)
        dy = tl.load(dy_ptr + base + cols).to(tl.float32)

        p = x * dy
        sq = tl.sum(x * x, axis=0)
        s = tl.sum(p * w, axis=0)

        r = 1.0 / tl.sqrt(sq * inv_d + eps)
        c = r * r * r * s * inv_d

        rw = r * w
        y = x * rw
        dx = dy * rw - x * c
        dw += p * r

        tl.store(y_ptr + base + cols, y.to(tl.float16))
        tl.store(dx_ptr + base + cols, dx.to(tl.float16))

    tl.atomic_add(dw_ptr + cols, dw, sem="relaxed")


def rmsnorm_fwd_bwd(x, w, dy, eps):
    n, d = x.shape
    rows = 8
    assert n % rows == 0 and (d & (d - 1)) == 0

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.zeros(d, dtype=torch.float32, device=x.device)

    _rmsnorm_fwd_bwd_kernel[(n // rows,)](
        x,
        w,
        dy,
        y,
        dx,
        dw,
        float(eps),
        D=d,
        ROWS=rows,
        num_warps=8,
    )
    return y, dx, dw
