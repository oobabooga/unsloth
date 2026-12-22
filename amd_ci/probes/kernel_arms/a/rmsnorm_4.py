import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_fused_kernel(
    x_ptr, dy_ptr, w_ptr, y_ptr, dx_ptr, part_ptr, counter_ptr,
    eps, M,
    N: tl.constexpr, CHUNK: tl.constexpr,
):
    # Each program keeps one full row of x and dy in registers, so memory is
    # traversed once. Rows are handed out dynamically through an atomic counter.
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([N], dtype=tl.float32)

    row = tl.atomic_add(counter_ptr, CHUNK, sem="relaxed")
    while row < M:
        for i in range(0, CHUNK):
            off = (row + i) * N
            x = tl.load(x_ptr + off + cols).to(tl.float32)
            dy = tl.load(dy_ptr + off + cols).to(tl.float32)

            sq = tl.sum(x * x, axis=0)
            s = tl.sum((x * dy) * w, axis=0)

            r = 1.0 / tl.sqrt(sq / N + eps)
            c = r * r * r * (s / N)

            xr = x * r
            tl.store(y_ptr + off + cols, (xr * w).to(tl.float16))
            tl.store(dx_ptr + off + cols, ((dy * r) * w - x * c).to(tl.float16))
            acc += xr * dy
        row = tl.atomic_add(counter_ptr, CHUNK, sem="relaxed")

    tl.store(part_ptr + pid * N + cols, acc)


@triton.jit
def _reduce_dw_kernel(
    part_ptr, dw_ptr, counter_ptr, P,
    N: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
):
    # Sums the per-program partial dw buffers and re-arms the row counter.
    pid = tl.program_id(0)
    cols = pid * COLS + tl.arange(0, COLS)
    acc = tl.zeros([COLS], dtype=tl.float32)
    for start in range(0, P, ROWS):
        rows = start + tl.arange(0, ROWS)
        ptrs = part_ptr + rows[:, None] * N + cols[None, :]
        v = tl.load(ptrs, mask=rows[:, None] < P, other=0.0)
        acc += tl.sum(v, axis=0)
    tl.store(dw_ptr + cols, acc)
    if pid == 0:
        tl.store(counter_ptr, 0)


_PROGRAMS_PER_SM = 4
_STATE = {}


def _new_state(device, n):
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    p = sms * _PROGRAMS_PER_SM
    part = torch.empty((p, n), dtype=torch.float32, device=device)
    counter = torch.zeros(1, dtype=torch.int32, device=device)
    return p, part, counter


@torch.no_grad()
def rmsnorm_fwd_bwd(x, w, dy, eps):
    m, n = x.shape
    device = x.device

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.empty(n, dtype=torch.float32, device=device)

    # Scratch is taken out of the cache while in use, so a failed launch can
    # never leave a dirty counter behind for the next call.
    key = (device, n, torch.cuda.current_stream(device).cuda_stream)
    state = _STATE.pop(key, None)
    if state is None:
        state = _new_state(device, n)
    p, part, counter = state

    chunk = 2 if m % 2 == 0 else 1
    _rmsnorm_fused_kernel[(p,)](
        x, dy, w, y, dx, part, counter,
        float(eps), m,
        N=n, CHUNK=chunk,
        num_warps=4,
    )

    cols = min(32, n)
    _reduce_dw_kernel[(n // cols,)](
        part, dw, counter, p,
        N=n, ROWS=128, COLS=cols,
        num_warps=4,
    )

    _STATE[key] = state
    return y, dx, dw
