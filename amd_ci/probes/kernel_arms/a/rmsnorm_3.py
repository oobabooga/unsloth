import time

import torch
import triton
import triton.language as tl


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


# Single pass over the data: each program walks CHUNK rows, R at a time. The whole
# row tile stays in registers, so x and dy are read once and y and dx written once.
# dw is accumulated in registers and flushed once per program.
@triton.jit
def _rmsnorm_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, dw_ptr,
    eps, inv_n,
    N: tl.constexpr, R: tl.constexpr, CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([N], dtype=tl.float32)
    base = pid * CHUNK * N
    offs = tl.arange(0, R)[:, None] * N + cols[None, :]

    for i in range(0, CHUNK, R):
        o = base + i * N + offs
        x = tl.load(x_ptr + o).to(tl.float32)
        dy = tl.load(dy_ptr + o).to(tl.float32)
        p = x * dy

        # both row reductions share one shared-memory round trip
        sxx, sxg = tl.reduce((x * x, p * w[None, :]), 1, _add2)
        r = 1.0 / tl.sqrt(sxx * inv_n + eps)
        c = sxg * inv_n * r * r * r

        rw = r[:, None] * w[None, :]
        tl.store(y_ptr + o, (x * rw).to(tl.float16))
        tl.store(dx_ptr + o, (dy * rw - c[:, None] * x).to(tl.float16))
        acc += tl.sum(p * r[:, None], axis=0)

    tl.atomic_add(dw_ptr + cols, acc, sem="relaxed")


# (rows per tile, rows per program, num_warps)
_CONFIGS = (
    (2, 16, 8),
    (2, 8, 8),
    (2, 32, 8),
    (1, 16, 8),
    (1, 16, 16),
    (2, 16, 16),
    (4, 16, 16),
)
_best = {}


def _launch(cfg, x, w, dy, y, dx, dw, eps):
    R, chunk, warps = cfg
    M, N = x.shape
    _rmsnorm_kernel[(M // chunk,)](
        x, w, dy, y, dx, dw,
        eps, 1.0 / N,
        N=N, R=R, CHUNK=chunk,
        num_warps=warps,
    )


def _tune(x, w, dy, y, dx, eps):
    # Runs once per (device, shape), during the first (warm-up) call.
    scratch = torch.zeros(x.shape[1], dtype=torch.float32, device=x.device)
    for cfg in _CONFIGS:  # compile and warm up
        _launch(cfg, x, w, dy, y, dx, scratch, eps)
    times = {cfg: float("inf") for cfg in _CONFIGS}
    for _ in range(4):
        for cfg in _CONFIGS:
            _launch(cfg, x, w, dy, y, dx, scratch, eps)
            torch.cuda.synchronize(x.device)
            t0 = time.perf_counter()
            for _ in range(8):
                _launch(cfg, x, w, dy, y, dx, scratch, eps)
            torch.cuda.synchronize(x.device)
            times[cfg] = min(times[cfg], time.perf_counter() - t0)
    return min(times, key=times.get)


@torch.no_grad()
def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    eps = float(eps)
    y = torch.empty_like(x)
    dx = torch.empty_like(x)

    key = (x.device, M, N)
    cfg = _best.get(key)
    if cfg is None:
        assert M % 32 == 0 and N >= 4096 and (N & (N - 1)) == 0
        cfg = _best[key] = _tune(x, w, dy, y, dx, eps)

    dw = torch.zeros(N, dtype=torch.float32, device=x.device)
    _launch(cfg, x, w, dy, y, dx, dw, eps)
    return y, dx, dw


def _reference(x, w, dy, eps):
    x = x.float()
    w = w.float()
    dy = dy.float()
    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    g = dy * w
    y = x * r * w
    dx = r * g - r**3 * x * (x * g).mean(-1, keepdim=True)
    dw = (x * r * dy).sum(0)
    return y, dx, dw


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    dy = torch.randn(8192, 4096, device="cuda", dtype=torch.float16)
    w = 1 + 0.1 * torch.randn(4096, device="cuda", dtype=torch.float16)
    eps = 1e-6

    out = rmsnorm_fwd_bwd(x, w, dy, eps)
    ref = _reference(x, w, dy, eps)
    for name, a, b in zip(("y", "dx", "dw"), out, ref):
        err = ((a.float() - b).norm() / b.norm()).item()
        print(f"{name}: rel L2 error {err:.2e}")
        assert err < 5e-3

    del out, ref
    for _ in range(10):
        rmsnorm_fwd_bwd(x, w, dy, eps)
    torch.cuda.synchronize()
    n = 100
    t0 = time.perf_counter()
    for _ in range(n):
        rmsnorm_fwd_bwd(x, w, dy, eps)
    torch.cuda.synchronize()
    print(f"config {list(_best.values())}, {(time.perf_counter() - t0) / n * 1e6:.1f} us per call")
