"""python run_measured.py run.py ARGS: Studio's own run.py plus, in R22Q_MEM, the time and the GPU memory of every denoiser forward. If the file R22Q_REAL exists it names the forward of the clip (counted from 1) whose
INT8 attention calls of 6 blocks are also run with the 16-bit kernel and in double precision on 256 query rows: the error of both on the real inputs. The clip still gets the INT8 result."""
import json, os, runpy, sys, threading, time
F = os.environ["R22Q_MEM"]; REAL = os.environ.get("R22Q_REAL", ""); S = {"n": 0, "call": 0, "real": 0, "tags": None, "steps": 0}; BLOCKS = (0, 10, 20, 30, 40, 49)
def module(n): return next((m for k, m in list(sys.modules.items()) if k.endswith("core.inference." + n) and m is not None), None)
def put(**k):
    with open(F, "a", encoding = "utf-8") as f: f.write(json.dumps({"t": round(time.time(), 2), **k}) + "\n")
def compare(I8, old, q, k, v, mode, kw):
    import torch
    n = q.shape[1]; call = S["call"]; S["call"] += 1; on = S["real"] and S["n"] == S["real"] and n >= 15000 and call in BLOCKS
    if not on: return old(q, k, v, mode, **kw)
    sync = torch.cuda.synchronize
    with torch.no_grad():
        sync(); t = time.perf_counter(); o = old(q, k, v, mode, **kw); sync(); ti = time.perf_counter() - t
        fb = kw.get("fallback"); t = time.perf_counter(); w = fb() if fb else I8.native_attention(q, k, v); sync(); tn = time.perf_counter() - t; H, D = q.shape[2:]
        tags = S["tags"]; tags = tags.reshape(-1) if tags is not None and tags.numel() == n else None; groups = {"all": torch.linspace(0, n - 1, 256, device = q.device).long()}
        if tags is not None:
            for name, i in (("video", 0), ("text", 1), ("audio", 2)):
                w0 = (tags == i).nonzero().reshape(-1).to(q.device)
                if len(w0): groups[name] = w0[torch.linspace(0, len(w0) - 1, min(256, len(w0)), device = q.device).long()]
        r = {}
        for name, idx in groups.items():
            ref = torch.stack([torch.softmax((q[0, idx, h].double() @ k[0, :, h].double().T) / D ** 0.5, -1) @ v[0, :, h].double() for h in range(H)], 1); den = ref.abs().mean()
            r[name] = {x: [round(float((y[0, idx].double() - ref).abs().mean() / den), 6), round(1 - float(torch.nn.functional.cosine_similarity(y[0, idx].double().flatten(), ref.flatten(), dim = 0)), 9)] for x, y in (("int8", o), ("bf16", w))}
        put(kind = "real", forward = S["n"], block = call, rows = n, int8_ms = round(ti * 1e3, 1), bf16_ms = round(tn * 1e3, 1), err = r)
    return o
def watch():
    M = "diffusers.models.transformers.transformer_minimax_h3"; cls = None
    while cls is None:
        time.sleep(0.05); cls = getattr(sys.modules.get(M), "MiniMaxH3Transformer3DModel", None)
    import torch
    c = torch.cuda; lock = threading.Lock(); top = [0, 0]; old = cls.__call__
    def hook():   # after the install at load: the op looks the kernel up by name at every call
        I8 = module("diffusion_int8_attention")
        if REAL and I8 is not None and not S.get("hooked"):
            f = I8.int8_attention_impl; S["hooked"] = 1; I8.int8_attention_impl = lambda q, k, v, mode = I8.MODE_MAIN, **kw: compare(I8, f, q, k, v, mode, kw)
    def stats():
        o = {}
        for n, key in (("video_minimax_h3_attn", "EXACT_START_STATS"), ("diffusion_int8_attention", "STATS")):
            m = module(n); o[key] = {k: v for k, v in dict(getattr(m, key, {})).items() if k in ("exact", "int8", "declined", "native")} if m else None
        return o
    def drain():
        with lock:
            top[0] = max(top[0], c.max_memory_allocated()); top[1] = max(top[1], c.max_memory_reserved()); v = (c.memory_allocated(), *top); c.reset_peak_memory_stats(); return v
    def call(self, *a, **k):   # __call__, not forward: Studio checks the source of forward
        hook(); tags = k.get("token_tags"); n = [int((tags == i).sum()) for i in (0, 1, 2)] if tags is not None else []
        if REAL:
            try: want = int(open(REAL).read().split()[0]); key = (want, os.stat(REAL).st_mtime_ns)   # written once per clip: the count starts again with every clip
            except Exception: want = 0; key = None
            if key != S.get("key"): S.update(real = want, n = 0, key = key)
        S.update(n = S["n"] + 1, call = 0, tags = tags); drain(); top[:] = [0, 0]; before = c.memory_allocated(); t = time.time()
        try: return old(self, *a, **k)
        except BaseException as e: put(kind = "forward_error", rows = sum(n), error = repr(e)[:300], peak = drain()[1], before = before); raise
        finally:
            c.synchronize(); d = drain(); put(kind = "forward", rows = sum(n), video_text_audio = n, before = before, peak = d[1], reserved = d[2], s = round(time.time() - t, 2), real = bool(S["real"] and S["n"] == S["real"]), calls = stats()); top[:] = [0, 0]
    cls.__call__ = call; put(kind = "hooked"); last = 0
    while True:
        time.sleep(0.5)
        if not c.is_initialized(): continue
        m = c.max_memory_allocated()
        if abs(m - last) > 64 << 20: last = m; free, total = c.mem_get_info(); put(kind = "sample", now = c.memory_allocated(), peak = m, reserved = c.memory_reserved(), free = free, total = total)
        drain()
if __name__ == "__main__":
    threading.Thread(target = watch, daemon = True).start(); sys.argv = sys.argv[1:]; sys.path[0] = os.path.dirname(os.path.abspath(sys.argv[0])); runpy.run_path(sys.argv[0], run_name = "__main__")
