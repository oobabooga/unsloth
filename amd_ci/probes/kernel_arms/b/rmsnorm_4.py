import torch
import triton
import triton.language as tl


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


# Persistent kernel: each program owns a contiguous, balanced range of rows.
# A whole row of x and dy is held in registers, so x and dy are read from
# memory once and y and dx are written once. dw is accumulated in registers
# and written as one partial row per program.
@triton.jit
def _rmsnorm_main(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, part_ptr,
    eps, num_programs,
    N: tl.constexpr, D: tl.constexpr, INV_D: tl.constexpr,
):
    pid = tl.program_id(0)
    start = (pid * N) // num_programs
    end = ((pid + 1) * N) // num_programs

    offs = tl.arange(0, D)
    w = tl.load(w_ptr + offs).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)

    for row in range(start, end):
        base = row * D
        x = tl.load(x_ptr + base + offs).to(tl.float32)
        dy = tl.load(dy_ptr + base + offs).to(tl.float32)

        # Both row reductions share a single synchronisation.
        ss, s = tl.reduce((x * x, (x * w) * dy), 0, _add2)

        r = 1.0 / tl.sqrt(ss * INV_D + eps)
        c = s * INV_D * r * r * r

        xr = x * r
        acc += xr * dy
        tl.store(y_ptr + base + offs, (xr * w).to(tl.float16))
        tl.store(dx_ptr + base + offs, (w * (dy * r) - x * c).to(tl.float16))

    tl.store(part_ptr + pid * D + offs, acc)


# Sums the per-program partial rows into dw.
@triton.jit
def _reduce_partials(
    part_ptr, dw_ptr, num_rows,
    D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * COLS + tl.arange(0, COLS)
    rows = tl.arange(0, ROWS)
    v = tl.load(
        part_ptr + rows[:, None] * D + cols[None, :],
        mask=rows[:, None] < num_rows,
        other=0.0,
    )
    tl.store(dw_ptr + cols, tl.sum(v, axis=0))


_SM_COUNT = {}


def _sm_count(device):
    idx = device.index
    if idx is None:
        idx = torch.cuda.current_device()
    n = _SM_COUNT.get(idx)
    if n is None:
        n = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT[idx] = n
    return n


def rmsnorm_fwd_bwd(x, w, dy, eps):
    N, D = x.shape
    assert D >= 32 and (D & (D - 1)) == 0, "last dimension must be a power of two >= 32"

    # Two 4-warp programs always fit on an SM, so everything runs in one wave.
    num_programs = min(2 * _sm_count(x.device), 512, N)
    rows_padded = 1
    while rows_padded < num_programs:
        rows_padded *= 2

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.empty(D, dtype=torch.float32, device=x.device)
    part = torch.empty((num_programs, D), dtype=torch.float32, device=x.device)

    _rmsnorm_main[(num_programs,)](
        x, w, dy, y, dx, part,
        float(eps), num_programs,
        N=N, D=D, INV_D=1.0 / D,
        num_warps=4,
    )
    _reduce_partials[(D // 32,)](
        part, dw, num_programs,
        D=D, ROWS=rows_padded, COLS=32,
        num_warps=8,
    )
    return y, dx, dw
