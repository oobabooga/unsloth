"""Seconds per GB (1e9 bytes) that each way of reading a safetensors file takes, in RAM and not. bench.py FILE"""
import ctypes, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, torch, safetensors
S = sys.argv[1]


def drop(f):
    k = ctypes.WinDLL("kernel32"); k.CreateFileW.restype = ctypes.c_void_p; k.CreateFileW.argtypes = (ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p); k.CloseHandle.argtypes = (ctypes.c_void_p,)
    k.CloseHandle(k.CreateFileW(f, 0x80000000, 7, None, 3, 0x20000000, None))


def st(clone, **k):
    def run(f):
        with safetensors.safe_open(f, framework = "pt", device = "cpu", **k) as h: return [h.get_tensor(n).clone() if clone else h.get_tensor(n) for n in h.keys()]
    return run


def threads(f):
    size = os.path.getsize(f); step = 8 << 20; b = np.empty(size, dtype = np.uint8); v = memoryview(b); mine = threading.local()
    def part(at):
        if not hasattr(mine, "h"): mine.h = open(f, "rb", buffering = 0)
        mine.h.seek(at); mine.h.readinto(v[at : at + step])
    with ThreadPoolExecutor(8) as p: list(p.map(part, range(0, size, step)))
    return b


out = {"bytes": os.path.getsize(S)}
for name, fn in (("mapped and copied", st(True)), ("pread", st(False, backend = "pread")), ("8 threads", threads)):
    q = out[name] = {"warm": [], "cold": []}
    for how in ("first", "warm", "warm", "cold", "cold"):
        if how == "cold" and os.name == "nt": drop(S)
        t = time.perf_counter(); x = fn(S); s = time.perf_counter() - t; del x
        if how != "first": q[how].append(round(s / os.path.getsize(S) * 1e9, 3))
print("BENCH " + json.dumps(out), flush = True)
