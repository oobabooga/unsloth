import torch
import triton
import triton.language as tl

# Single pass over memory: each program holds one whole row (x, dy) in registers,
# reduces it, then writes y and dx straight from registers. Rows are handed out
# dynamically through an atomic ticket counter (the next ticket is fetched while the
# current row's loads are in flight). dw is accumulated in registers across all rows
# a program handles, spilled once per program, and summed by a small second kernel.
#
#   r  = 1 / sqrt(mean(x^2) + eps)
#   y  = x * r * w
#   dx = r * w * dy - x * r^3 * sum(x * w * dy) / N
#   dw = sum_rows(x * r * dy)


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


@triton.jit
def _rmsnorm_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, part_ptr, counter_ptr,
    eps, inv_n,
    n_rows,
    N: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([N], dtype=tl.float32)

    row = tl.atomic_add(counter_ptr, 1, sem="relaxed")
    while row < n_rows:
        offs = row * N + cols
        x16 = tl.load(x_ptr + offs)
        dy16 = tl.load(dy_ptr + offs)
        # Grab the next row now, so its latency overlaps with the loads above.
        next_row = tl.atomic_add(counter_ptr, 1, sem="relaxed")

        x = x16.to(tl.float32)
        dy = dy16.to(tl.float32)

        sq, s = tl.reduce((x * x, x * dy * w), 0, _add2)
        r = 1.0 / tl.sqrt(sq * inv_n + eps)
        c = r * r * r * s * inv_n

        rdy = dy * r
        y = x * (w * r)
        dx = rdy * w - x * c
        acc += x * rdy

        tl.store(y_ptr + offs, y.to(tl.float16))
        tl.store(dx_ptr + offs, dx.to(tl.float16))
        row = next_row

    tl.store(part_ptr + pid * N + cols, acc)


@triton.jit
def _dw_reduce_kernel(
    part_ptr, dw_ptr, counter_ptr,
    P: tl.constexpr, N: tl.constexpr,
    RB: tl.constexpr, CB: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = pid * CB + tl.arange(0, CB)
    acc = tl.zeros([RB, CB], dtype=tl.float32)
    for start in range(0, P, RB):
        rows = start + tl.arange(0, RB)
        ptrs = part_ptr + rows[:, None] * N + cols[None, :]
        acc += tl.load(ptrs, mask=(rows < P)[:, None], other=0.0)
    tl.store(dw_ptr + cols, tl.sum(acc, axis=0))
    # Re-arm the ticket counter for the next call (same stream, so ordered).
    if pid == 0:
        tl.store(counter_ptr, 0)


_STATE = {}


def _get_state(device):
    st = _STATE.get(device)
    if st is None:
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        counter = torch.zeros(1, dtype=torch.int32, device=device)
        st = (counter, 4 * sms)
        _STATE[device] = st
    return st


@torch.no_grad()
def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    device = x.device
    counter, max_programs = _get_state(device)
    P = min(max_programs, M)

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.empty(N, dtype=torch.float32, device=device)
    part = torch.empty((P, N), dtype=torch.float32, device=device)

    _rmsnorm_kernel[(P,)](
        x, w, dy, y, dx, part, counter,
        float(eps), 1.0 / N,
        M,
        N=N,
        num_warps=8,
    )

    CB = 32
    _dw_reduce_kernel[(N // CB,)](
        part, dw, counter,
        P=P, N=N, RB=128, CB=CB,
        num_warps=4,
    )
    return y, dx, dw
