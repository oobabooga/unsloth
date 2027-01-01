# R52E_HOOK=FILE: writes one JSON line per kernel whose block sizes PyTorch times (every size with its time), and one per denoising step (sum of the raw bits of the scheduler's result). It changes no result. R52E_LLAMA=FOLDER: HiDream's fourth text encoder from this folder.
import os, sys
def _go(path):
    import functools, json, threading, time
    lock = threading.Lock()
    def put(**r):
        with lock, open(path, "a") as f: f.write(json.dumps({"t": round(time.time(), 3), "pid": os.getpid(), **r}) + "\n")
    def bench(m):
        C = m.CachingAutotuner; old = C.benchmark_all_configs
        @functools.wraps(old)
        def new(self, *a, **k):
            got = old(self, *a, **k)
            try: put(kind="timed", fn=self.fn.__name__, ms=[[{x: v for x, v in l.config.kwargs.items()} | {"warps": l.config.num_warps}, round(float(t), 6)] for l, t in got.items()])
            except Exception as x: put(kind="error", what=repr(x)[:200])
            return got
        C.benchmark_all_configs = new; put(kind="on", what="timings")
    def peak(at):      # R52E_PEAK: highest card memory since the last mark
        import torch
        if os.environ.get("R52E_PEAK") and torch.cuda.is_available(): put(kind="peak", at=at, mib=torch.cuda.max_memory_allocated() >> 20, reserved_mib=torch.cuda.max_memory_reserved() >> 20); torch.cuda.reset_peak_memory_stats()
    def post(c):
        old = c.postprocess
        @functools.wraps(old)
        def new(self, *a, **k):
            try: peak("decode")
            except Exception as x: put(kind="error", what=repr(x)[:200])
            return old(self, *a, **k)
        c.postprocess = new; put(kind="on", what="peak")
    def step(c):
        old = c.__dict__["step"]
        @functools.wraps(old)
        def new(self, *a, **k):
            out = old(self, *a, **k)
            try:
                import torch
                peak("step")
                x = out[0] if isinstance(out, (tuple, list)) else getattr(out, "prev_sample", out)
                if isinstance(x, torch.Tensor): b = x.detach().contiguous(); put(kind="step", cls=type(self).__name__, shape=list(b.shape), bits=int(b.view({2: torch.int16, 4: torch.int32, 8: torch.int64}[b.element_size()]).to(torch.int64).sum()), sq=float(b.float().square().mean()))
            except Exception as x: put(kind="error", what=repr(x)[:200])
            return out
        c.step = new
    def loop():
        seen, done = set(), False
        while True:
            m = sys.modules.get("torch._inductor.runtime.triton_heuristics")
            if not done and m is not None and hasattr(getattr(m, "CachingAutotuner", None), "benchmark_all_configs"): bench(m); done = True
            for n, mod in list(sys.modules.items()):
                if ("schedul" in n and n.startswith(("diffusers.", "core.inference"))) or n == "core.inference.diffusion_moss_image":
                    for c in list(vars(mod).values()) if mod is not None else []:
                        if isinstance(c, type) and c.__name__.endswith("Scheduler") and "step" in c.__dict__ and c not in seen: seen.add(c); step(c); put(kind="on", what=c.__name__)
            v = getattr(sys.modules.get("diffusers.image_processor"), "VaeImageProcessor", None)
            if os.environ.get("R52E_PEAK") and v is not None and v not in seen and "postprocess" in v.__dict__: seen.add(v); post(v)
            l = os.environ.get("R52E_LLAMA")
            for h in (sys.modules.get("core.inference.diffusion_hidream"), sys.modules.get("core.inference.diffusion")) if l else ():
                if getattr(h, "HIDREAM_LLAMA_REPO", l) != l: h.HIDREAM_LLAMA_REPO = l; put(kind="on", what="llama")
            time.sleep(0.02 if not done else 0.25)
    threading.Thread(target=loop, daemon=True, name="r52e").start()
if os.environ.get("R52E_HOOK"): _go(os.environ["R52E_HOOK"])
