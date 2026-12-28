"""Seconds per GB (1e9 bytes) that each way of reading takes, files in RAM and not. bench.py GGUF SAFETENSORS"""
import ctypes, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import gguf, numpy as np, torch, safetensors
from core.inference import diffusion_gguf_mmap as gm, page_read_ahead as pr
from diffusers.models import model_loading_utils as mlu
G, S = sys.argv[1:3]; stock = mlu.load_gguf_checkpoint; gm.install_gguf_mmap(); new = mlu.load_gguf_checkpoint


def drop(f):
    if os.name != "nt": return
    k = ctypes.WinDLL("kernel32"); k.CreateFileW.restype = ctypes.c_void_p; k.CreateFileW.argtypes = (ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p); k.CloseHandle.argtypes = (ctypes.c_void_p,)
    k.CloseHandle(k.CreateFileW(f, 0x80000000, 7, None, 3, 0x20000000, None))


def gg(fn, n):
    def run(f): os.environ["UNSLOTH_DIFFUSION_GGUF_READ_THREADS"] = str(n); return fn(f)
    return run


def st(clone, **k):
    def run(f):
        with safetensors.safe_open(f, framework = "pt", device = "cpu", **k) as h: return [h.get_tensor(n).clone() if clone else h.get_tensor(n) for n in h.keys()]
    return run


def st8(f):
    size = os.path.getsize(f); step = 8 << 20; b = np.empty(size, dtype = np.uint8); v = memoryview(b); mine = threading.local()
    def part(at):
        if not hasattr(mine, "h"): mine.h = open(f, "rb", buffering = 0)
        mine.h.seek(at); mine.h.readinto(v[at : at + step])
    with ThreadPoolExecutor(8) as p: list(p.map(part, range(0, size, step)))
    return b


ways = [("gguf, main's copy", G, gg(stock, 0)), *((f"gguf, {n} thread(s)", G, gg(new, n)) for n in (1, 2, 4, 8, 16)), ("safetensors, mapped and copied", S, st(True)), ("safetensors, pread", S, st(False, backend = "pread")), ("safetensors, 8 threads", S, st8)]
out = {"fast_drive": {f[-40:]: pr._drive_is_fast(os.path.realpath(f)) for f in (G, S)}, "cores": os.cpu_count(), "s_per_gb": {}}
for name, f, fn in ways:
    q = out["s_per_gb"][name] = {"warm": [], "cold": []}
    for how in ("warm0", "warm", "warm", "cold", "cold"):
        try:
            if how == "cold": drop(f)
            t = time.perf_counter(); x = fn(f); s = time.perf_counter() - t; del x
            if how != "warm0": q[how].append(round(s / os.path.getsize(f) * 1e9, 3))
        except Exception as e: q[how.strip("0")].append(repr(e)[:200])
share = "\\\\localhost\\" + G[0] + "$" + G[2:]
if os.name == "nt" and os.path.exists(share):
    os.environ.pop("UNSLOTH_DIFFUSION_GGUF_READ_THREADS", None); from core.inference import gguf_threaded_read as tr; out["share"] = {"threads": tr.read_threads(share), "main": [], "new": []}
    for k, fn in (("main", stock), ("new", new), ("new", new), ("main", stock)): t = time.perf_counter(); fn(share); out["share"][k].append(round((time.perf_counter() - t) / os.path.getsize(G) * 1e9, 3))
print("BENCH " + json.dumps(out), flush = True)
