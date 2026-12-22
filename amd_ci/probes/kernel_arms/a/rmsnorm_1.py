import torch
import triton
import triton.language as tl

# Rows handled by one program; each program keeps its dw partial in registers.
ROWS_PER_PROG = 16
# Columns handled by one program of the final dw reduction.
COLS_PER_PROG = 32


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, part_ptr,
    eps, inv_d,
    D: tl.constexpr,
    ROWS: tl.constexpr,
):
    # One full row per iteration: x and dy are read once, stay in registers
    # across the row reduction, then y and dx are written.
    pid = tl.program_id(0)
    cols = tl.arange(0, D)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)

    start = pid * ROWS
    for row in range(start, start + ROWS):
        offs = row * D + cols
        x = tl.load(x_ptr + offs).to(tl.float32)
        g = tl.load(dy_ptr + offs).to(tl.float32)

        p = x * g
        # s = sum(x^2), t = sum(x * w * dy), in a single reduction
        s, t = tl.reduce((x * x, p * w), 0, _add2)

        r = 1.0 / tl.sqrt(s * inv_d + eps)
        c = r * r * r * t * inv_d

        acc += p * r
        rw = w * r
        tl.store(y_ptr + offs, (x * rw).to(tl.float16))
        tl.store(dx_ptr + offs, (g * rw - x * c).to(tl.float16))

    tl.store(part_ptr + pid * D + cols, acc)


@triton.jit
def _sum_partials_kernel(
    part_ptr, dw_ptr,
    D: tl.constexpr,
    P: tl.constexpr,
    BC: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * BC + tl.arange(0, BC)
    rows = tl.arange(0, P)
    v = tl.load(part_ptr + rows[:, None] * D + cols[None, :])
    tl.store(dw_ptr + cols, tl.sum(v, axis=0))


def rmsnorm_fwd_bwd(x, w, dy, eps):
    n, d = x.shape
    n_prog = n // ROWS_PER_PROG
    dev = x.device

    y = torch.empty((n, d), dtype=torch.float16, device=dev)
    dx = torch.empty((n, d), dtype=torch.float16, device=dev)
    dw = torch.empty((d,), dtype=torch.float32, device=dev)
    part = torch.empty((n_prog, d), dtype=torch.float32, device=dev)

    _rmsnorm_fwd_bwd_kernel[(n_prog,)](
        x, w, dy, y, dx, part,
        float(eps), 1.0 / d,
        D=d, ROWS=ROWS_PER_PROG,
        num_warps=8,
    )
    _sum_partials_kernel[(d // COLS_PER_PROG,)](
        part, dw,
        D=d, P=n_prog, BC=COLS_PER_PROG,
        num_warps=8,
    )
    return y, dx, dw
