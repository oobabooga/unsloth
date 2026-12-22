"""RMSNorm forward + backward in one fused Triton kernel.

Per row:  s = sum(x*x), p = sum(x*w*dy), r = 1/sqrt(s/D + eps)
          y  = x*r*w
          dx = r*(w*dy - x*(r*r*p/D))
          dw += x*r*dy

Each row of x and dy is read from memory once and stays in registers between the
reduction and the output stage. dw is accumulated in registers over many rows and
merged with one atomic add per program.

Two ways of handing out rows are implemented (hardware grid scheduling, and
persistent programs pulling rows from an atomic counter). The first call for a
given device and shape times a few configurations and keeps the fastest, so it is
slow (compilation + tuning); later calls are a memset plus one kernel launch.
This file was written without access to a GPU: it has not been run or timed.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _row(x_ptr, dy_ptr, y_ptr, dx_ptr, w, acc, cols, row, eps, D: tl.constexpr):
    off = row * D + cols
    x = tl.load(x_ptr + off).to(tl.float32)
    dy = tl.load(dy_ptr + off).to(tl.float32)
    g = w * dy
    s = tl.sum(x * x, axis=0)
    p = tl.sum(x * g, axis=0)
    r = 1.0 / tl.sqrt(s / D + eps)
    c = r * r * p / D
    xr = x * r
    tl.store(y_ptr + off, (xr * w).to(tl.float16))
    tl.store(dx_ptr + off, (r * (g - x * c)).to(tl.float16))
    return acc + xr * dy


@triton.jit
def _grid_kernel(x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, buf_ptr, eps,
                 D: tl.constexpr, ROWS: tl.constexpr):
    # Fixed group of ROWS rows per program.
    base = tl.program_id(0) * ROWS
    cols = tl.arange(0, D)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    for i in range(ROWS):
        acc = _row(x_ptr, dy_ptr, y_ptr, dx_ptr, w, acc, cols, base + i, eps, D)
    tl.atomic_add(buf_ptr + cols, acc, sem="relaxed")


@triton.jit
def _dyn_kernel(x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, buf_ptr, eps, M,
                D: tl.constexpr, ROWS: tl.constexpr):
    # Persistent programs. buf[D] is a zero-initialised counter of row groups,
    # kept as float32 (exact for these counts) so one memset covers everything.
    cols = tl.arange(0, D)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([D], dtype=tl.float32)
    first = tl.atomic_add(buf_ptr + D, 1.0, sem="relaxed").to(tl.int32) * ROWS
    base = first
    while base < M:
        for i in range(ROWS):
            acc = _row(x_ptr, dy_ptr, y_ptr, dx_ptr, w, acc, cols, base + i, eps, D)
        base = tl.atomic_add(buf_ptr + D, 1.0, sem="relaxed").to(tl.int32) * ROWS
    if first < M:
        tl.atomic_add(buf_ptr + cols, acc, sem="relaxed")


# (kind, num_warps, rows per group)
_CONFIGS = [
    ("dyn", 16, 1),
    ("dyn", 16, 2),
    ("dyn", 8, 1),
    ("dyn", 8, 2),
    ("dyn", 32, 1),
    ("dyn", 32, 2),
    ("grid", 16, 4),
    ("grid", 16, 8),
]
_PAD = 32
_best = {}


def _launch(cfg, sms, x, w, dy, y, dx, eps, M, D):
    kind, warps, rows = cfg
    buf = torch.zeros(D + _PAD, dtype=torch.float32, device=x.device)
    if kind == "dyn":
        # Fill all 64 warp slots per SM; surplus programs find no rows and exit.
        nprog = min(sms * (64 // warps), M // rows)
        _dyn_kernel[(nprog,)](x, w, dy, y, dx, buf, eps, M,
                              D=D, ROWS=rows, num_warps=warps)
    else:
        _grid_kernel[(M // rows,)](x, w, dy, y, dx, buf, eps,
                                   D=D, ROWS=rows, num_warps=warps)
    return buf


def _tune(sms, x, w, dy, y, dx, eps, M, D):
    for cfg in _CONFIGS:  # compile and warm up
        for _ in range(2):
            _launch(cfg, sms, x, w, dy, y, dx, eps, M, D)
    torch.cuda.synchronize(x.device)
    times = {cfg: float("inf") for cfg in _CONFIGS}
    for _ in range(5):
        for cfg in _CONFIGS:
            _launch(cfg, sms, x, w, dy, y, dx, eps, M, D)
            t0 = torch.cuda.Event(enable_timing=True)
            t1 = torch.cuda.Event(enable_timing=True)
            t0.record()
            for _ in range(8):
                _launch(cfg, sms, x, w, dy, y, dx, eps, M, D)
            t1.record()
            t1.synchronize()
            times[cfg] = min(times[cfg], t0.elapsed_time(t1))
    return min(times, key=times.get)


@torch.no_grad()
def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, D = x.shape
    eps = float(eps)
    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    key = (x.device, M, D)
    entry = _best.get(key)
    if entry is None:
        if D & (D - 1) or M % 8:
            raise ValueError("needs a power-of-two width and a row count divisible by 8")
        with torch.cuda.device(x.device):
            sms = torch.cuda.get_device_properties(x.device).multi_processor_count
            entry = (_tune(sms, x, w, dy, y, dx, eps, M, D), sms)
        _best[key] = entry
    cfg, sms = entry
    buf = _launch(cfg, sms, x, w, dy, y, dx, eps, M, D)
    return y, dx, buf[:D]


def _reference(x, w, dy, eps):
    x = x.float()
    w = w.float()
    dy = dy.float()
    r = torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)
    y = x * r * w
    p = (x * w * dy).sum(-1, keepdim=True)
    dx = r * w * dy - x * (r ** 3) * p / x.shape[-1]
    dw = (x * r * dy).sum(0)
    return y, dx, dw


if __name__ == "__main__":
    torch.manual_seed(0)
    M, D, eps = 8192, 4096, 1e-6
    x = torch.randn(M, D, device="cuda", dtype=torch.float16)
    dy = torch.randn(M, D, device="cuda", dtype=torch.float16)
    w = (1 + 0.1 * torch.randn(D, device="cuda")).to(torch.float16)

    out = rmsnorm_fwd_bwd(x, w, dy, eps)
    for name, a, b in zip(("y", "dx", "dw"), out, _reference(x, w, dy, eps)):
        err = ((a.float() - b).norm() / b.norm()).item()
        print(f"{name}: rel L2 {err:.2e} {'ok' if err < 5e-3 else 'FAIL'}")

    n = 100
    for _ in range(10):
        rmsnorm_fwd_bwd(x, w, dy, eps)
    torch.cuda.synchronize()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    for _ in range(n):
        rmsnorm_fwd_bwd(x, w, dy, eps)
    t1.record()
    torch.cuda.synchronize()
    print("config:", next(iter(_best.values()))[0])
    print(f"{t0.elapsed_time(t1) / n * 1e3:.1f} us per call")
