"""Windows: the real fast_upload of a mapped file that is NOT in RAM, through the mapping (0) or from the file (1), alone or beside the page's reader (page_read_ahead). Counts the bytes the drives really gave. coldbench.py BACKEND FILE [GiB]"""
import ctypes, hashlib, json, os, subprocess as sp, sys, time


def purge(path):
    """Opening a file unbuffered while nobody else holds it empties it out of the file cache."""
    k = ctypes.WinDLL("kernel32", use_last_error=True); k.CreateFileW.restype = ctypes.c_void_p; k.CreateFileW.argtypes = (ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p); k.CloseHandle.argtypes = (ctypes.c_void_p,)
    h = k.CreateFileW(path, 0x80000000, 1, None, 3, 0x20000000, None)
    if h in (None, ctypes.c_void_p(-1).value): raise ctypes.WinError(ctypes.get_last_error())
    k.CloseHandle(h)


def arm(backend, path, beside):
    sys.path.insert(0, backend); import psutil, torch; from safetensors import safe_open; from core.inference import diffusion_fast_load as fl, page_read_ahead as pr
    class L:
        def __getattr__(self, n): return lambda f, *a, **k: print("LOG", f % a if a else f, flush=True)
    torch.zeros(1).cuda(); m = torch.nn.Module(); io = lambda: psutil.disk_io_counters().read_bytes; b0 = io(); reader = None; t0 = time.perf_counter()
    if beside == "page":
        pr._drive_is_fast = lambda _p: True; pr._PROBE_BYTES = 1 << 60; reader = pr._Reader([path], L(), "a"); reader.thread.start(); time.sleep(0.5); reader.make_way("a"); reader.load_reads([path])
    t = time.perf_counter()
    with safe_open(path, framework="pt", device="cpu") as f:
        for k in f.keys(): m.register_buffer(k, f.get_slice(k)[...])
    with fl.fast_upload([m], "cuda", logger=L()): m.to("cuda")
    row = {"arm": os.environ["UNSLOTH_DIFFUSION_MAPPED_FILE_READ"], "beside": beside, "upload_s": round(time.perf_counter() - t, 2)}
    if reader: reader.thread.join(120); row["reader_gib"] = round(reader.read_bytes / 2**30, 2); row["reader_ended"] = reader.ended
    row["all_s"] = round(time.perf_counter() - t0, 2); row["from_drive_gib"] = round((io() - b0) / 2**30, 2); row["file_gib"] = round(os.path.getsize(path) / 2**30, 2)
    row["sha"] = hashlib.sha256(repr([int(b.sum()) for b in m.buffers()]).encode()).hexdigest()[:12]; print("ROW " + json.dumps(row), flush=True); os._exit(0)


if __name__ == "__main__":
    if sys.argv[1] == "arm": arm(*sys.argv[2:])
    backend, path = sys.argv[1:3]; g = float(sys.argv[3]) if len(sys.argv) > 3 else 6
    import torch; from safetensors.torch import save_file
    save_file({f"b{i:03d}": torch.randint(-2**62, 2**62, (4 << 20,), dtype=torch.int64) for i in range(int(g * 32))}, path); time.sleep(5)
    for a, beside in [("0", "alone"), ("1", "alone"), ("1", "page"), ("0", "page"), ("0", "page"), ("1", "page"), ("1", "alone"), ("0", "alone"), ("0", "alone"), ("1", "alone"), ("1", "page"), ("0", "page")]:
        purge(path); sp.run([sys.executable, "-u", os.path.abspath(__file__), "arm", backend, path, beside], env=dict(os.environ, UNSLOTH_DIFFUSION_MAPPED_FILE_READ=a), timeout=300)
    os.remove(path); print("=== DONE", flush=True)
