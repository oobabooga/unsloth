"""Fused RMSNorm forward + backward in Triton.

Kernel 1 keeps a whole 4096-wide row in registers, so x and dy are read once and
y and dx written once. Each program walks every P-th row and accumulates its share
of dw in registers. Kernel 2 sums the P partial dw vectors.

P = 2 programs per SM: chosen from a register-file estimate, not from a measurement.
This file has not been run or timed; `python <file>` runs an accuracy check.
"""
import torch
import triton
import triton.language as tl

PROGS_PER_SM = 2
_SM_COUNT = {}


@triton.jit
def _add_pair(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, part_ptr,
    eps, inv_n,
    M: tl.constexpr, N: tl.constexpr, P: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([N], dtype=tl.float32)

    for row in range(pid, M, P):
        off = row * N + cols
        x = tl.load(x_ptr + off).to(tl.float32)
        dy = tl.load(dy_ptr + off).to(tl.float32)

        xw = x * w
        # One joint reduction: sum(x*x) and sum(x*w*dy)
        ss, s = tl.reduce((x * x, xw * dy), 0, _add_pair)

        r = 1.0 / tl.sqrt(ss * inv_n + eps)
        c = s * r * r * r * inv_n

        g = dy * r
        tl.store(y_ptr + off, (xw * r).to(tl.float16))
        tl.store(dx_ptr + off, (g * w - x * c).to(tl.float16))
        acc += g * x

    tl.store(part_ptr + pid * N + cols, acc)


@triton.jit
def _sum_partials_kernel(
    part_ptr, dw_ptr,
    N: tl.constexpr, P: tl.constexpr, P_PAD: tl.constexpr, COLS: tl.constexpr,
):
    cols = tl.program_id(0) * COLS + tl.arange(0, COLS)
    rows = tl.arange(0, P_PAD)
    ptrs = part_ptr + rows[:, None] * N + cols[None, :]
    v = tl.load(ptrs, mask=rows[:, None] < P, other=0.0)
    tl.store(dw_ptr + cols, tl.sum(v, axis=0))


def _num_programs(device, m):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SM_COUNT.get(idx)
    if sms is None:
        sms = torch.cuda.get_device_properties(idx).multi_processor_count
        _SM_COUNT[idx] = sms
    return min(m, sms * PROGS_PER_SM)


def rmsnorm_fwd_bwd(x, w, dy, eps):
    m, n = x.shape  # n must be a power of two (4096 here)
    p = _num_programs(x.device, m)
    p_pad = 1 << (p - 1).bit_length()
    cols = 32

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.empty(n, dtype=torch.float32, device=x.device)
    part = torch.empty((p, n), dtype=torch.float32, device=x.device)

    _rmsnorm_fwd_bwd_kernel[(p,)](
        x, w, dy, y, dx, part,
        float(eps), 1.0 / n,
        M=m, N=n, P=p,
        num_warps=8,
    )
    _sum_partials_kernel[(n // cols,)](
        part, dw,
        N=n, P=p, P_PAD=p_pad, COLS=cols,
        num_warps=8,
    )
    return y, dx, dw


def _reference(x, w, dy, eps):
    xf = x.float().requires_grad_(True)
    wf = w.float().requires_grad_(True)
    r = torch.rsqrt((xf * xf).mean(-1, keepdim=True) + eps)
    y = xf * r * wf
    dx, dw = torch.autograd.grad((y * dy.float()).sum(), (xf, wf))
    return y.detach(), dx, dw


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    dy = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    w = 1 + 0.1 * torch.randn(4096, device="cuda", dtype=torch.float16)
    out = rmsnorm_fwd_bwd(x, w, dy, 1e-6)
    ref = _reference(x, w, dy, 1e-6)
    for name, a, b in zip(("y", "dx", "dw"), out, ref):
        err = ((a.float() - b).norm() / b.norm()).item()
        print(f"{name}: rel L2 = {err:.3e}")
        assert err < 5e-3, name
