import torch
import triton
import triton.language as tl

# y  = x * r * w,                 r = (mean(x^2) + eps)^-0.5
# dx = r * (w * dy - x * r^2 * s / D),  s = sum_j x_j * w_j * dy_j
# dw = sum_i r_i * x_i * dy_i
#
# Each program holds a full row of x and dy in registers, so x and dy are read
# exactly once and y and dx are written exactly once. dw is accumulated in
# registers over ROWS rows, spilled as a partial sum, then reduced by a second
# small kernel.

ROWS_PER_PROG = 16


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    y_ptr,
    dx_ptr,
    part_ptr,
    eps,
    D: tl.constexpr,
    ROWS: tl.constexpr,
    INV_D: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, D)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)

    for i in range(0, ROWS):
        offs = (pid * ROWS + i) * D + cols
        x = tl.load(x_ptr + offs).to(tl.float32)
        dy = tl.load(dy_ptr + offs).to(tl.float32)

        sq = tl.sum(x * x, axis=0)
        s = tl.sum(x * dy * w, axis=0)

        r = 1.0 / tl.sqrt(sq * INV_D + eps)
        c = s * INV_D * r * r * r

        rw = w * r
        y = x * rw
        dx = dy * rw - x * c
        tl.store(y_ptr + offs, y.to(tl.float16))
        tl.store(dx_ptr + offs, dx.to(tl.float16))

        acc += (x * r) * dy

    tl.store(part_ptr + pid * D + cols, acc)


@triton.jit
def _sum_partials_kernel(
    part_ptr,
    dw_ptr,
    D: tl.constexpr,
    ITERS: tl.constexpr,
    BR: tl.constexpr,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BC + tl.arange(0, BC)
    rows = tl.arange(0, BR)
    offs = rows[:, None] * D + cols[None, :]
    acc = tl.zeros([BR, BC], dtype=tl.float32)
    for i in range(0, ITERS):
        acc += tl.load(part_ptr + i * BR * D + offs)
    tl.store(dw_ptr + cols, tl.sum(acc, axis=0))


@torch.no_grad()
def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, D = x.shape
    P = M // ROWS_PER_PROG
    BR, BC = 128, 32
    assert D & (D - 1) == 0 and D % BC == 0
    assert P * ROWS_PER_PROG == M and P % BR == 0

    dev = x.device
    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.empty(D, dtype=torch.float32, device=dev)
    part = torch.empty((P, D), dtype=torch.float32, device=dev)

    _rmsnorm_fwd_bwd_kernel[(P,)](
        x, w, dy, y, dx, part, float(eps),
        D=D, ROWS=ROWS_PER_PROG, INV_D=1.0 / D,
        num_warps=8,
    )
    _sum_partials_kernel[(D // BC,)](
        part, dw,
        D=D, ITERS=P // BR, BR=BR, BC=BC,
        num_warps=4,
    )
    return y, dx, dw
