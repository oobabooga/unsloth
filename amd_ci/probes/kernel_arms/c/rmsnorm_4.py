# Single-pass RMSNorm forward + backward in Triton.
#
# The work is limited by memory bandwidth, so x and dy are read once and y and dx
# are written once. A program holds one full row in registers, does both row
# reductions together, then writes y and dx.
# Rows are claimed from an atomic counter so that all SMs finish together. dw is
# accumulated in registers across the rows of a program and flushed once.
#
# Not run or timed by the author: the design choices below are unmeasured.
import torch
import triton
import triton.language as tl


@triton.jit
def _add2(a0, a1, b0, b1):
    return a0 + b0, a1 + b1


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, dw_ptr, cnt_ptr,
    eps,
    M: tl.constexpr,
    N: tl.constexpr,
    INV_N: tl.constexpr,
):
    row = tl.atomic_add(cnt_ptr, 1, sem="relaxed")
    # Programs that start after all rows are claimed exit without touching dw.
    if row < M:
        cols = tl.arange(0, N)
        w = tl.load(w_ptr + cols).to(tl.float32)
        acc = tl.zeros([N], dtype=tl.float32)

        while row < M:
            off = row * N + cols
            xh = tl.load(x_ptr + off)
            dh = tl.load(dy_ptr + off)
            # Claim the next row while the loads above are in flight.
            nxt = tl.atomic_add(cnt_ptr, 1, sem="relaxed")

            xf = xh.to(tl.float32)
            df = dh.to(tl.float32)
            g = df * w

            # ss = sum(x*x), sg = sum(x*w*dy)
            ss, sg = tl.reduce((xf * xf, xf * g), 0, _add2)
            r = 1.0 / tl.sqrt(ss * INV_N + eps)
            coef = sg * INV_N * r * r

            xr = xf * r
            tl.store(y_ptr + off, (xr * w).to(tl.float16))
            tl.store(dx_ptr + off, (g * r - xr * coef).to(tl.float16))
            acc += xr * df

            row = nxt

        tl.atomic_add(dw_ptr + cols, acc, sem="relaxed")


_SM_COUNT = {}


def _sm_count(device):
    n = _SM_COUNT.get(device)
    if n is None:
        n = torch.cuda.get_device_properties(device).multi_processor_count
        _SM_COUNT[device] = n
    return n


def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    y = torch.empty_like(x)
    dx = torch.empty_like(x)

    # One zeroed buffer holds dw and the row counter, so there is only one fill.
    buf = torch.zeros(N + 64, dtype=torch.float32, device=x.device)
    dw = buf[:N]
    cnt = buf[N + 32:N + 33].view(torch.int32)

    # More programs than fit at once is harmless: late ones find no rows and exit.
    grid = (min(M, 4 * _sm_count(x.device)),)
    _rmsnorm_fwd_bwd_kernel[grid](
        x, w, dy, y, dx, dw, cnt,
        float(eps),
        M=M, N=N, INV_N=1.0 / N,
        num_warps=8,
    )
    return y, dx, dw


def _reference(x, w, dy, eps):
    xf, wf, df = x.float(), w.float(), dy.float()
    n = xf.shape[-1]
    r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    g = df * wf
    y = xf * r * wf
    dx = r * g - xf * r.pow(3) * (xf * g).sum(-1, keepdim=True) / n
    dw = (xf * r * df).sum(0)
    return y, dx, dw


if __name__ == "__main__":
    torch.manual_seed(0)
    M, N, eps = 8192, 4096, 1e-6
    x = torch.randn(M, N, device="cuda", dtype=torch.float16)
    dy = torch.randn(M, N, device="cuda", dtype=torch.float16)
    w = torch.randn(N, device="cuda", dtype=torch.float16)

    out = rmsnorm_fwd_bwd(x, w, dy, eps)
    ref = _reference(x, w, dy, eps)
    for name, a, b in zip(("y", "dx", "dw"), out, ref):
        err = ((a.float() - b).norm() / b.norm()).item()
        print(f"{name}: rel L2 = {err:.3e} {'OK' if err < 5e-3 else 'FAIL'}")
    del out, ref

    for _ in range(20):
        rmsnorm_fwd_bwd(x, w, dy, eps)
    times = []
    for _ in range(50):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        rmsnorm_fwd_bwd(x, w, dy, eps)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e))
    times.sort()
    print(f"median {times[len(times) // 2] * 1e3:.1f} us, min {times[0] * 1e3:.1f} us")
