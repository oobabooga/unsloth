"""Times the kernels inside the denoiser steps of one image model, the same file in both programs. Pictures 2, 4, 6 of a server are timed,
1, 3, 5 only at the step borders (what the timers cost). Off without P29F. Everything between two timed kernels is reported as the gap it is."""
import json, os, sys, threading, time

LABEL = os.environ.get("P29F") or ""; STEPS = 8
S = {"pic": -1, "i": STEPS, "timed": False, "tid": None, "deep": False, "ops": [], "marks": [], "err": [], "sizes": {}, "hooks": [], "done": []}
POOL = []


def _ev():
    import torch

    e = POOL.pop() if POOL else torch.cuda.Event(enable_timing = True)
    e.record()
    return e


def op(label, call):
    if not S["timed"] or S["deep"] or threading.get_ident() != S["tid"]:
        return call()
    h = time.perf_counter(); a = _ev(); S["deep"] = True
    try:
        return call()
    finally:
        S["deep"] = False; S["ops"].append((label, h, a, _ev()))


def _flush():
    import torch

    marks, ops = S["marks"], S["ops"]
    S["marks"], S["ops"] = [], []
    if len(marks) < 2:
        return
    torch.cuda.synchronize()
    out = {"label": LABEL, "pic": S["pic"], "timed": S["timed"], "pid": os.getpid(), "steps": []}
    for (h0, e0), (h1, e1) in zip(marks, marks[1:]):
        row = {"gpu_ms": round(e0.elapsed_time(e1), 3), "host_ms": round((h1 - h0) * 1e3, 3), "ops": []}
        for label, h, a, b in ops:
            if h0 <= h < h1:
                row["ops"].append([label, round(e0.elapsed_time(a), 4), round(a.elapsed_time(b), 4), round((h - h0) * 1e3, 3)])
        out["steps"].append(row)
    for _, e in marks:
        POOL.append(e)
    for _, _, a, b in ops:
        POOL.extend((a, b))
    S["done"].append(out); _write(out)


def _write(out):
    try:
        work = os.environ.get("AMD_CI_WORK")
        d = os.path.join(work, "out", "p29f") if work else os.path.join(os.path.dirname(os.path.abspath(__file__)), "p29f_out")
        os.makedirs(d, exist_ok = True)
        with open(os.path.join(d, f"{LABEL}_{os.getpid()}.jsonl"), "a", encoding = "utf-8") as f:
            f.write(json.dumps(out) + "\n")
    except Exception as exc:  # noqa: BLE001
        S["err"].append(repr(exc))
    g = [s["gpu_ms"] for s in out.get("steps", [])]
    print("P29F " + json.dumps({k: v for k, v in out.items() if k != "steps"} | {"gpu_ms": g, "ops": [len(s["ops"]) for s in out.get("steps", [])],
                                "err": S["err"][-2:]}), file = sys.stderr, flush = True)


def border(first):
    """Once per denoiser step, on the render's own thread."""
    try:
        if first:
            _flush(); S["pic"] += 1; S["tid"] = threading.get_ident(); S["timed"] = S["pic"] in (2, 4, 6)
            if S["pic"] == 7:
                _micro()
        S["marks"].append((time.perf_counter(), _ev()))
    except Exception as exc:  # noqa: BLE001 - never break a render
        S["err"].append(repr(exc)[:300])


def _micro():
    """PyTorch's attention alone at this model's size, in this process: is it the same speed in both programs?"""
    import torch
    import torch.nn.functional as F

    rows = max((int(n) for n in S["sizes"]), key = lambda n: S["sizes"][n], default = 4224); out = {"label": LABEL, "micro": {}, "rows": rows}
    q, k, v = (torch.randn(1, 30, rows, 128, device = "cuda", dtype = torch.bfloat16) for _ in range(3))
    from torch.nn.attention import SDPBackend as B, sdpa_kernel

    for name, back in (("as set", None), ("flash", B.FLASH_ATTENTION), ("mem_efficient", B.EFFICIENT_ATTENTION), ("as set again", None)):
        try:
            t = []
            for i in range(14):
                a = _ev()
                if back is None:
                    F.scaled_dot_product_attention(q, k, v)
                else:
                    with sdpa_kernel(back):
                        F.scaled_dot_product_attention(q, k, v)
                b = _ev(); t.append((a, b))
            torch.cuda.synchronize(); out["micro"][name] = sorted(round(a.elapsed_time(b), 3) for a, b in t)[:10]
        except Exception as exc:  # noqa: BLE001
            out["micro"][name] = repr(exc)[:200]
    x = torch.randn(rows, 3840, device = "cuda", dtype = torch.bfloat16); t = []
    for i in range(12):  # a plain copy: how fast this process reads and writes memory
        a = _ev(); x.clone(); t.append((a, _ev()))
    torch.cuda.synchronize(); out["micro"]["copy"] = sorted(round(a.elapsed_time(b), 4) for a, b in t)[:8]
    _write(out)


def _size(n):
    S["sizes"][n] = S["sizes"].get(n, 0) + 1


def _studio():
    """Waits for the two modules that a render needs, then wraps the kernel launch and the scheduler's step."""
    launch = step = False
    for _ in range(36000):
        try:
            m = sys.modules.get(__name__.rpartition(".")[0] + ".diffusion_native_w8a8_rdna")
            if not launch and m is not None and hasattr(m, "w8a8_mm") and hasattr(m, "_run"):
                real = m._run

                def run(fn, grid, *a, **k):
                    name = getattr(fn, "__name__", None) or getattr(getattr(fn, "fn", None), "__name__", "kernel")
                    if S["timed"]:
                        x = a[0]; _size(x.shape[0]); name = f"{name} {x.shape[0]}x{x.shape[1]}" + (f">{a[1].shape[0]}" if "mm" in name else "")
                    return op(name, lambda: real(fn, grid, *a, **k))

                m._run = run; launch = True; S["hooks"].append("launch")
            d = sys.modules.get("diffusers.schedulers.scheduling_flow_match_euler_discrete")
            c = getattr(d, "FlowMatchEulerDiscreteScheduler", None)
            if not step and c is not None:
                old = c.step

                def new(self, *a, **k):
                    border(getattr(self, "_step_index", None) is None)
                    return old(self, *a, **k)

                new.__wrapped__ = old; c.step = new; step = True; S["hooks"].append("step")
            if launch and step:
                print("P29F hooks " + LABEL, file = sys.stderr, flush = True)
                return
        except Exception as exc:  # noqa: BLE001
            S["err"].append(repr(exc)[:300])
        time.sleep(0.1)


class _Lib:
    """The other program's native kernels, each call by name with its sizes."""

    def __init__(self, real):
        self.__dict__["_r"] = real; self.__dict__["_w"] = {}

    def __getattr__(self, name):
        w = self._w.get(name)
        if w is None:
            f = getattr(self._r, name)
            if not callable(f) or isinstance(f, type):
                return f

            def w(*a, **k):
                if not S["timed"]:
                    return f(*a, **k)
                n = [x for x in a if type(x) is int and 16 <= x < 10**6]
                if n and "gemm" in name:
                    _size(n[0])
                return op(name + " " + "x".join(map(str, n[:4])), lambda: f(*a, **k))

            self._w[name] = w
        return w


def other(mod):
    """Called at the end of the model file: the step border is the model's own call, 8 per picture."""
    if not LABEL:
        return
    hit = 0
    for name, m in list(sys.modules.items()):
        if name.endswith("_kitchen.backends.hip") and hasattr(m, "_C") and not isinstance(m._C, _Lib):
            m._C = _Lib(m._C); hit += 1
    att = mod.optimized_attention_masked
    mod.optimized_attention_masked = lambda *a, **k: op("attention", lambda: att(*a, **k))
    old = mod.NextDiT.forward

    def forward(self, *a, **k):
        S["i"] = (S["i"] + 1) % STEPS if S["i"] < STEPS else 0
        border(S["i"] == 0)
        return old(self, *a, **k)

    mod.NextDiT.forward = forward
    print(f"P29F hooks {LABEL} libs {hit}", file = sys.stderr, flush = True)


def studio():
    if LABEL:
        threading.Thread(target = _studio, name = "p29f", daemon = True).start()
