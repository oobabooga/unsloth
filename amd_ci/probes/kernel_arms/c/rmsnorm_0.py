"""RMSNorm forward + backward fused into a single Triton pass.

    s  = mean(x^2) + eps,  r = s^-0.5
    y  = x * r * w
    dx = r * w * dy - x * r^3 * sum(x * w * dy) / N
    dw = sum over rows of (x * r * dy)

A whole row of x and dy (4096 float16 each) is held in registers, so each input
is read from DRAM once and each output is written once. Every program handles
ROWS rows, accumulates its share of dw in registers, and adds it to the result
with relaxed atomics at the end, so no second reduction kernel is needed.

Not benchmarked here: ROWS and NUM_WARPS were picked by analysis (register use,
occupancy, bytes in flight). They are the two knobs to sweep on the target GPU.
"""
import torch
import triton
import triton.language as tl

ROWS = 16
NUM_WARPS = 4


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr,
    w_ptr,
    dy_ptr,
    y_ptr,
    dx_ptr,
    dw_ptr,
    eps,
    inv_n,
    N: tl.constexpr,
    ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, N)

    w = tl.load(w_ptr + cols).to(tl.float32)
    dw_acc = tl.zeros([N], dtype=tl.float32)

    first = pid * ROWS
    for i in range(ROWS):
        base = (first + i) * N

        # Issue both loads before any use so that they overlap.
        xh = tl.load(x_ptr + base + cols)
        gh = tl.load(dy_ptr + base + cols)
        x = xh.to(tl.float32)
        wg = w * gh.to(tl.float32)

        sq = tl.sum(x * x, axis=0)
        dot = tl.sum(x * wg, axis=0)

        r = 1.0 / tl.sqrt(sq * inv_n + eps)
        c = r * r * dot * inv_n

        xr = x * r
        y = xr * w
        dx = wg * r - xr * c
        dw_acc += xr * gh.to(tl.float32)

        tl.store(y_ptr + base + cols, y.to(tl.float16))
        tl.store(dx_ptr + base + cols, dx.to(tl.float16))

    tl.atomic_add(dw_ptr + cols, dw_acc, sem="relaxed")


def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    assert M % ROWS == 0, "row count must be a multiple of ROWS"
    assert N & (N - 1) == 0, "row length must be a power of two"

    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.zeros(N, dtype=torch.float32, device=x.device)

    _rmsnorm_fwd_bwd_kernel[(M // ROWS,)](
        x,
        w,
        dy,
        y,
        dx,
        dw,
        float(eps),
        1.0 / N,
        N=N,
        ROWS=ROWS,
        num_warps=NUM_WARPS,
    )
    return y, dx, dw


def _reference(x, w, dy, eps):
    x, w, dy = x.float(), w.float(), dy.float()
    n = x.shape[-1]
    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    y = x * r * w
    dot = (x * w * dy).sum(-1, keepdim=True)
    dx = r * w * dy - x * r**3 * dot / n
    dw = (x * r * dy).sum(0)
    return y, dx, dw


if __name__ == "__main__":
    torch.manual_seed(0)
    M, N, eps = 8192, 4096, 1e-6
    x = torch.randn(M, N, device="cuda", dtype=torch.float16)
    w = torch.randn(N, device="cuda", dtype=torch.float16)
    dy = torch.randn(M, N, device="cuda", dtype=torch.float16)

    out = rmsnorm_fwd_bwd(x, w, dy, eps)
    ref = _reference(x, w, dy, eps)
    for name, a, b in zip(("y", "dx", "dw"), out, ref):
        err = ((a.float() - b).norm() / b.norm()).item()
        print(f"{name}: rel L2 = {err:.3e} {'ok' if err < 5e-3 else 'FAIL'}")

    for _ in range(20):
        rmsnorm_fwd_bwd(x, w, dy, eps)
    times = []
    for _ in range(100):
        t0 = torch.cuda.Event(enable_timing=True)
        t1 = torch.cuda.Event(enable_timing=True)
        t0.record()
        rmsnorm_fwd_bwd(x, w, dy, eps)
        t1.record()
        torch.cuda.synchronize()
        times.append(t0.elapsed_time(t1))
    times.sort()
    print(f"median {times[len(times) // 2] * 1e3:.1f} us, min {times[0] * 1e3:.1f} us")
