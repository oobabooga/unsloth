import torch
import triton
import triton.language as tl

ROWS_PER_PROG = 8  # rows handled by one program (its dw partial stays in registers)
RED_COLS = 16      # columns handled by one program of the dw reduction


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


# A whole row (x and dy) is held in registers, so each input is read exactly once
# and each output is written exactly once.
@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, part_ptr, eps,
    N: tl.constexpr, R: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([N], dtype=tl.float32)
    base = pid * R * N

    for i in range(R):
        offs = base + i * N + cols
        x = tl.load(x_ptr + offs).to(tl.float32)
        dy = tl.load(dy_ptr + offs).to(tl.float32)
        g = dy * w

        # sum(x^2) and sum(x * dy * w) in one combined reduction
        sq, s = tl.reduce((x * x, x * g), 0, _add2)

        r = 1.0 / tl.sqrt(sq * (1.0 / N) + eps)
        k = r * r * r * s * (1.0 / N)

        xr = x * r
        tl.store(y_ptr + offs, (xr * w).to(tl.float16))
        tl.store(dx_ptr + offs, (g * r - x * k).to(tl.float16))
        acc += xr * dy

    tl.store(part_ptr + pid * N + cols, acc)


# Sum the per-program dw partials; all loads of a program are in flight at once.
@triton.jit
def _reduce_dw_kernel(
    part_ptr, dw_ptr,
    P: tl.constexpr, N: tl.constexpr, C: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * C + tl.arange(0, C)
    rows = tl.arange(0, P)
    v = tl.load(part_ptr + rows[:, None] * N + cols[None, :])
    tl.store(dw_ptr + cols, tl.sum(v, axis=0))


def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    P = M // ROWS_PER_PROG
    dev = x.device

    y = torch.empty((M, N), dtype=torch.float16, device=dev)
    dx = torch.empty((M, N), dtype=torch.float16, device=dev)
    dw = torch.empty((N,), dtype=torch.float32, device=dev)
    part = torch.empty((P, N), dtype=torch.float32, device=dev)

    _rmsnorm_fwd_bwd_kernel[(P,)](
        x, w, dy, y, dx, part, float(eps),
        N=N, R=ROWS_PER_PROG,
        num_warps=8,
    )
    _reduce_dw_kernel[(N // RED_COLS,)](
        part, dw,
        P=P, N=N, C=RED_COLS,
        num_warps=8,
    )
    return y, dx, dw
