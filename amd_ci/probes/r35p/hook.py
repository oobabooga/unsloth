# sitecustomize of the server: how a GGUF file is read (R35P_ARM = main, map, thr), with the seconds of reading and of the copy to the card.
import functools, os, sys, threading, time
ARM = os.environ.get("R35P_ARM", "main")


def say(*a): print("R35P", *a, flush = True)


def timed(fn, arm):
    @functools.wraps(fn)
    def read(path, *a, **k):
        t = time.perf_counter(); out = fn(path, *a, **k); say("read", arm, round(time.perf_counter() - t, 3), "s", os.path.getsize(path), os.path.basename(str(path))); return out
    read._r35p = True
    return read


def threads_read(path, return_tensors = False):
    """diffusers' loader with the bytes read by 8 threads; nothing stays mapped."""
    from concurrent.futures import ThreadPoolExecutor
    import gguf, numpy as np, torch
    from diffusers.quantizers.gguf.utils import SUPPORTED_GGUF_QUANT_TYPES, GGUFParameter
    from gguf import GGUFReader
    reader = GGUFReader(path); rows = [(str(t.name), t.tensor_type, int(t.data_offset), t.data.shape, t.data.dtype, int(t.data.nbytes)) for t in reader.tensors]; del reader
    plain = (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16); out, jobs, step, mine, files = {}, [], 16 << 20, threading.local(), []
    for name, kind, at, shape, dtype, n in rows:
        q = kind not in plain
        if q and kind not in SUPPORTED_GGUF_QUANT_TYPES: raise ValueError(f"{name} has a quantization type: {kind} which is unsupported.")
        a = np.empty(shape, dtype = dtype); v = memoryview(a.reshape(-1).view(np.uint8)); w = torch.from_numpy(a); out[name] = GGUFParameter(w, quant_type = kind) if q else w
        jobs += [(v[i : i + step], at + i) for i in range(0, n, step)]
    def fill(job):
        v, at = job; f = getattr(mine, "f", None)
        if f is None: f = mine.f = open(path, "rb", buffering = 0); files.append(f)
        f.seek(at); done = 0
        while done < len(v):
            n = f.readinto(v[done:])
            if not n: raise OSError(f"{path}: short read")
            done += n
    try:
        with ThreadPoolExecutor(8) as pool: list(pool.map(fill, jobs))
    finally:
        for f in files: f.close()
    return out


def stock_timed():
    from diffusers.models import model_loading_utils as mlu
    f = mlu.load_gguf_checkpoint
    if not getattr(f, "_r35p", False): mlu.load_gguf_checkpoint = timed(f, "stock")


def patch_reader(m):
    if ARM != "main": say("arm", ARM); return  # the new code logs its own seconds
    def enabled():
        who = sys._getframe(1).f_code.co_name
        if who == "install_gguf_mmap": stock_timed()
        return ARM == "map" or (ARM == "thr" and who == "install_gguf_mmap")
    if ARM != "main": m._mapped_load_gguf_checkpoint = timed(m._mapped_load_gguf_checkpoint if ARM == "map" else threads_read, ARM)
    m.gguf_mmap_enabled = enabled; say("arm", ARM)


def patch_copy(m):
    real = m._ring_copy
    @functools.wraps(real)
    def ring(sources, *a, **k):
        sources = list(sources); t = time.perf_counter(); out = real(sources, *a, **k); say("copy", round(time.perf_counter() - t, 3), "s", sum(x.numel() * x.element_size() for x in sources)); return out
    m._ring_copy = ring


def patch_memory(m):
    if os.environ.get("R35P_STREAM"): m.DeviceMemory.is_unified = property(lambda s: False); say("memory not shared, as told")


WANT = {"core.inference.diffusion_gguf_mmap": ("uninstall_gguf_mmap", patch_reader), "core.inference.diffusion_fast_load": ("upload_mapped", patch_copy), "core.inference.diffusion_memory": ("raise_on_unified_memory_shortfall", patch_memory)}


def wait():
    f = None
    while True:
        time.sleep(0.02)
        for k in list(WANT):
            m = sys.modules.get(k)
            if m is not None and hasattr(m, WANT[k][0]):
                try: WANT.pop(k)[1](m)
                except Exception as e: say("HOOK FAILED", k, repr(e))
        try:
            t = sys.modules.get("torch")
            if t is None or not t.cuda.is_initialized() or time.time() % 0.1 > 0.021: continue
            f = f or open(os.path.join(os.environ["R35P_MEM"], "mem_%d.txt" % os.getpid()), "a", buffering = 1)
            f.write("%.2f %d %d\n" % (time.time(), t.cuda.memory_allocated(0), t.cuda.memory_reserved(0)))
        except Exception: pass


if os.environ.get("R35P_MEM"): threading.Thread(target = wait, daemon = True).start()
_here = os.path.dirname(os.path.abspath(__file__))
for _d in sys.path if __name__ == "sitecustomize" else ():  # the sitecustomize that this one hides still runs
    _p = os.path.join(_d or ".", "sitecustomize.py")
    if os.path.isfile(_p) and os.path.abspath(os.path.dirname(_p)) != _here:
        exec(compile(open(_p, encoding = "utf-8").read(), _p, "exec"), {"__name__": "sitecustomize", "__file__": _p}); break
