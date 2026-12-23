"""What does it cost to take a warm checkpoint through a file mapping (faults + unmap) against plain reads into the same ring? CPU only, Windows and Linux.
unmapbench.py [GiB] -> one fresh process per arm, mirrored. Prints ROW json."""
import ctypes, json, os, subprocess as sp, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
CH = 16 << 20; NB = 16; NT = 8; WIN = os.name == "nt"
class MBI(ctypes.Structure):
    _fields_ = [("Base", ctypes.c_void_p), ("Alloc", ctypes.c_void_p), ("AProt", ctypes.c_ulong), ("Part", ctypes.c_ushort), ("Size", ctypes.c_size_t), ("State", ctypes.c_ulong), ("Prot", ctypes.c_ulong), ("Type", ctypes.c_ulong)]
def query(a):
    k = ctypes.WinDLL("kernel32", use_last_error=True); k.VirtualQuery.argtypes = (ctypes.c_void_p, ctypes.POINTER(MBI), ctypes.c_size_t); k.VirtualQuery.restype = ctypes.c_size_t
    m = MBI(); assert k.VirtualQuery(a, ctypes.byref(m), ctypes.sizeof(m)); return m
def name(a):
    p = ctypes.WinDLL("kernel32", use_last_error=True); f = p.K32GetMappedFileNameW; p.GetCurrentProcess.restype = ctypes.c_void_p; f.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_ulong); b = ctypes.create_unicode_buffer(2048); n = f(p.GetCurrentProcess(), a, b, 2048); return b.value if n else None
def rss():
    try:
        import psutil; m = psutil.Process().memory_info(); return round(m.rss / 2**30, 2), round(getattr(m, "private", 0) / 2**30, 2)
    except Exception: return None
def ticker(stop, worst):
    last = time.perf_counter()
    while not stop.is_set(): time.sleep(0.002); n = time.perf_counter(); worst[0] = max(worst[0], n - last); last = n
def arm(kind, path):
    import torch
    n = os.path.getsize(path); ring = [torch.zeros(CH, dtype=torch.uint8) for _ in range(NB)]; row = {"arm": kind, "GiB": round(n / 2**30, 2)}
    t = time.perf_counter(); st = torch.UntypedStorage.from_file(path, shared=False, nbytes=n); flat = torch.empty(0, dtype=torch.uint8).set_(st, 0, (n,)); half = [flat[: n // 2], flat[n // 2 :]]; row["map_s"] = round(time.perf_counter() - t, 3); ptr = st.data_ptr()
    if kind == "check" :
        if WIN:
            t = time.perf_counter(); m = query(ptr + CH + 123); row["query_untouched_ms"] = round((time.perf_counter() - t) * 1e3, 3); row["untouched"] = [m.Alloc == ptr, hex(m.Prot), hex(m.AProt), hex(m.Type), m.Size >> 20]
            int(flat[::4096].sum()); t = time.perf_counter(); m = query(ptr); row["query_touched_ms"] = round((time.perf_counter() - t) * 1e3, 3); row["touched"] = [hex(m.Prot), m.Size >> 20]
            flat[5 << 20] = 7; m = query(ptr); w = query(ptr + (5 << 20)); after = query(ptr + (5 << 20) + 4096); row["written"] = [hex(m.Prot), m.Size, hex(w.Prot), w.Size, hex(after.Prot)]
            nm = name(ptr); row["name"] = nm[:40]
            t = time.perf_counter()
            with open("\\\\?\\GLOBALROOT" + nm, "rb", buffering=0) as h: h.seek(CH); b = h.read(64); row["globalroot_ok"] = b == bytes(flat[CH:CH + 64].tolist()); row["fstat_same"] = os.path.samestat(os.fstat(h.fileno()), os.stat(path))
            row["open_ms"] = round((time.perf_counter() - t) * 1e3, 3)
        print("ROW " + json.dumps(row), flush=True); os._exit(0)
    loc = threading.local(); jobs = [(o, min(CH, n - o)) for o in range(0, n, CH)]; views = [memoryview(r.numpy()) for r in ring]; free = threading.Semaphore(NB); lock = threading.Lock(); slots = list(range(NB))
    def one(j):
        o, s = j
        with lock: k = slots.pop()
        if kind == "read":
            h = getattr(loc, "h", None) or open(path, "rb", buffering=0); loc.h = h; h.seek(o); got = 0
            while got < s: got += h.readinto(views[k][got:s])
        else: ring[k][:s].copy_(flat[o:o + s])
        with lock: slots.append(k)
    stop = threading.Event(); worst = [0.0]; th = threading.Thread(target=ticker, args=(stop, worst)); th.start()
    t = time.perf_counter()
    with ThreadPoolExecutor(NT) as p: list(p.map(one, jobs))
    row["ring_s"] = round(time.perf_counter() - t, 3); row["stall_ring_ms"] = round(worst[0] * 1e3, 1); worst[0] = 0.0; row["rss_after"] = rss()
    t = time.perf_counter(); del st, half, flat; row["unmap_s"] = round(time.perf_counter() - t, 3); time.sleep(0.05); row["stall_unmap_ms"] = round(worst[0] * 1e3, 1); stop.set(); th.join()
    row["sum_s"] = round(row["ring_s"] + row["unmap_s"], 3); print("ROW " + json.dumps(row), flush=True); os._exit(0)
if sys.argv[1:2] == ["arm"]: arm(*sys.argv[2:])
g = float(sys.argv[1]) if len(sys.argv) > 1 else 6; path = os.path.abspath("unmapbench.bin"); b = os.urandom(CH)
with open(path, "wb") as h:
    for i in range(int(g * 2**30) // CH): h.write(i.to_bytes(8, "little") + b[8:])
with open(path, "rb", buffering=0) as h:
    while h.read(CH): pass
print("cpus", os.cpu_count(), sys.platform, sys.version.split()[0], flush=True)
for a in "check map read read map map read read map".split(): sp.run([sys.executable, "-u", os.path.abspath(__file__), "arm", a, path], timeout=600)
os.remove(path); print("=== DONE", flush=True)
