"""Fused RMSNorm forward + backward in a single Triton kernel.

Not run or timed while writing: the launch configuration is therefore measured
on the actual GPU during the first call (warm-up) and cached afterwards.

Design
  * Each program holds one full row of x and dy in registers, so x and dy are read
    from memory exactly once and y and dx are written exactly once.
  * Both row reductions, sum(x*x) and sum(x*dy*w), share one tuple reduction.
  * dw is accumulated in registers over all rows of a program and flushed once with
    relaxed atomics.
  * Rows are split evenly over (SM count * k) programs. k and num_warps are tuned.

Math, with g = dy * w and N = x.shape[-1]
  r  = 1 / sqrt(mean(x*x) + eps)
  y  = x * r * w
  dx = r * g - x * r^3 * sum(x * g) / N
  dw = sum over rows of x * r * dy
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _add2(a0, b0, a1, b1):
    return a0 + a1, b0 + b1


@triton.jit
def _rmsnorm_fwd_bwd_kernel(
    x_ptr, w_ptr, dy_ptr, y_ptr, dx_ptr, dw_ptr,
    eps, num_programs,
    M: tl.constexpr, N: tl.constexpr,
):
    pid = tl.program_id(0)
    row_start = (pid * M) // num_programs
    row_end = ((pid + 1) * M) // num_programs

    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    acc = tl.zeros([N], dtype=tl.float32)

    for row in range(row_start, row_end):
        offs = row * N + cols
        x = tl.load(x_ptr + offs).to(tl.float32)
        dy = tl.load(dy_ptr + offs).to(tl.float32)
        g = dy * w

        sxx, sxg = tl.reduce((x * x, x * g), 0, _add2)

        r = 1.0 / tl.sqrt(sxx * (1.0 / N) + eps)
        c = r * r * r * sxg * (1.0 / N)

        xr = x * r
        tl.store(y_ptr + offs, (xr * w).to(tl.float16))
        tl.store(dx_ptr + offs, (g * r - x * c).to(tl.float16))
        acc += xr * dy

    tl.atomic_add(dw_ptr + cols, acc, sem="relaxed")


_WARPS = (8, 16, 32)
_PROGRAMS_PER_SM = (1, 2, 3, 4, 6, 8, 12)
_best_config = {}


def _launch(x, w, dy, y, dx, dw, eps, M, N, programs, warps):
    _rmsnorm_fwd_bwd_kernel[(programs,)](
        x, w, dy, y, dx, dw, eps, programs, M=M, N=N, num_warps=warps
    )


def _tune(x, w, dy, y, dx, dw, eps, M, N):
    """Time every configuration round-robin on the real inputs, return the fastest."""
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count
    programs = sorted({min(M, sms * k) for k in _PROGRAMS_PER_SM})
    configs = []
    last_error = None
    for warps in _WARPS:
        try:
            for p in programs:
                _launch(x, w, dy, y, dx, dw, eps, M, N, p, warps)
            torch.cuda.synchronize(x.device)
            configs.extend((p, warps) for p in programs)
        except Exception as e:  # this num_warps does not compile here
            last_error = e
    if not configs:
        raise last_error

    reps, skip = 13, 2
    events = {c: [] for c in configs}
    for rep in range(reps):
        for c in configs:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            _launch(x, w, dy, y, dx, dw, eps, M, N, *c)
            end.record()
            if rep >= skip:
                events[c].append((start, end))
    torch.cuda.synchronize(x.device)

    def median_ms(c):
        times = sorted(s.elapsed_time(e) for s, e in events[c])
        return times[len(times) // 2]

    return min(configs, key=median_ms)


def rmsnorm_fwd_bwd(x, w, dy, eps):
    M, N = x.shape
    eps = float(eps)
    y = torch.empty_like(x)
    dx = torch.empty_like(x)
    dw = torch.zeros(N, dtype=torch.float32, device=x.device)

    key = (x.device.index, M, N)
    config = _best_config.get(key)
    if config is None:
        with torch.cuda.device(x.device):
            config = _tune(x, w, dy, y, dx, dw, eps, M, N)
        _best_config[key] = config
        dw.zero_()  # tuning runs accumulated into dw

    _launch(x, w, dy, y, dx, dw, eps, M, N, *config)
    return y, dx, dw
