"""Prints where the seconds of a LoRA change go. Timers only, no change of behaviour."""
import collections, importlib.abc, importlib.machinery, sys, time
T = collections.Counter(); N = collections.Counter()


def timed(name, f):
    def g(*a, **k):
        t = time.perf_counter()
        try: return f(*a, **k)
        finally: T[name] += time.perf_counter() - t; N[name] += 1
    return g


def patch(s):
    import torch
    from core.inference import video_gguf_lora as g, video_lora as v, video_lora_diffs as d
    real, place = s.prepare, d.every_place
    g.factors = timed("factors", g.factors); v._side_branch_deltas = timed("read", v._side_branch_deltas); s._plan = timed("plan", s._plan)

    def every_place(m):
        put = timed("every_place", place)(m); return timed("put", put)

    d.every_place = every_place

    def prepare(m, *a, **k):
        T.clear(); N.clear(); t = time.perf_counter(); w = real(m, *a, **k); T["prepare"] = time.perf_counter() - t
        import core.inference.video_minimax_h3_residency as h
        p0 = next(iter(s._held(m).values())).lora_B[v.SIDE_BRANCH_ADAPTER].weight; print("SWAPTIME factor before:", p0.device, tuple(p0.shape), p0.stride(), p0.dtype, p0.is_inference(), flush = True)

        def write():
            y, e = torch.cuda.synchronize, h._host_empty_cache; torch.cuda.synchronize = timed("sync", y); t = time.perf_counter()
            try: return w()
            finally: torch.cuda.synchronize = y; T["write"] = time.perf_counter() - t; print("SWAPTIME", {q: (round(x, 2), N[q]) for q, x in T.most_common()}, flush = True)
        return write

    s.prepare = prepare


class L(importlib.abc.Loader):
    def __init__(self, w): self.w = w
    def create_module(self, s): return self.w.create_module(s)
    def exec_module(self, m):
        self.w.exec_module(m)
        from core.inference import video_gguf_lora as g
        if hasattr(g, "factors"): patch(m)  # not in the base


class F(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target = None):
        if name != "core.inference.video_lora_swap": return None
        s = importlib.machinery.PathFinder.find_spec(name, path)
        if s is not None and s.loader is not None: s.loader = L(s.loader)
        return s


sys.meta_path.insert(0, F())
