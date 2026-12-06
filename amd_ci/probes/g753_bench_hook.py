"""Records every Triton autotune bench (kernel, config, timings, wall) and every JIT compile."""
import collections
import time

RECORDS = []
TAG = [None]
ST = collections.defaultdict(float)
CN = collections.defaultdict(int)


def install():
    import triton.runtime.autotuner as ta
    orig = ta.Autotuner._bench

    def _bench(self, *args, config, **meta):
        t = time.perf_counter()
        res = orig(self, *args, config=config, **meta)
        dt = time.perf_counter() - t
        try:
            name = getattr(getattr(self, "base_fn", None), "__name__", None) or getattr(self.fn, "__name__", "?")
        except Exception:  # noqa: BLE001
            name = "?"
        kw = dict(config.kwargs)
        try:
            timing = [float(x) for x in (res if isinstance(res, (list, tuple)) else [res])]
        except Exception:  # noqa: BLE001
            timing = [str(res)]
        RECORDS.append({"kernel": name, "M": kw.get("BLOCK_SIZE_M"), "N": kw.get("BLOCK_SIZE_N"),
                        "K": kw.get("BLOCK_SIZE_K"), "w": config.num_warps, "s": config.num_stages,
                        "ms": timing, "wall_s": round(dt, 3),
                        "tag": TAG[0]})
        ST["bench"] += dt
        CN["bench"] += 1
        return res

    ta.Autotuner._bench = _bench
    try:
        import triton.runtime.jit as tj
        oc = tj.JITFunction._do_compile

        def _do_compile(self, *a, **k):
            t = time.perf_counter()
            try:
                return oc(self, *a, **k)
            finally:
                ST["jit"] += time.perf_counter() - t
                CN["jit"] += 1

        tj.JITFunction._do_compile = _do_compile
    except Exception:  # noqa: BLE001
        pass
