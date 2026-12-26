"""LTX-2.5's text encoder and the disk: the copy into RAM of a load's first prompt, and new prompts whose weights stay in the file.
argv: copy|prompts BACKEND_DIR OUT_JSON MINUTES. Every run starts with the encoder file out of the page cache. R27P_TINY=1: a small random encoder (rehearsal)."""
import contextlib, ctypes, gc, json, mmap, os, statistics, sys, tempfile, threading, time, traceback
from pathlib import Path
T0 = time.time(); WHAT, BACKEND, OUT, LIMIT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), float(sys.argv[4]) * 60
TINY, WIN, LINUX = os.environ.get("R27P_TINY") == "1", sys.platform == "win32", sys.platform.startswith("linux")
if WHAT == "copy": os.environ["UNSLOTH_ROCM_SHARED_MAPPING"] = "0"      # as on an NVIDIA card
sys.path.insert(0, BACKEND)
R = {"what": WHAT, "runs": [], "errors": [], "notes": []}
def save(): OUT.parent.mkdir(parents = True, exist_ok = True); OUT.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
def say(*a): print(f"[{time.time() - T0:6.0f}s]", *a, flush = True)
def left(): return LIMIT - (time.time() - T0)
import psutil
from core.inference import video_ltx25_te_worker as W
CFG = {"repo": "unsloth/LTX-2.5-FP8", "device": "cuda:0", "dtype": "bfloat16", "resident": False, "te_quant": "int8", "hosted_only": WHAT == "prompts", "local_files_only": False}
if not TINY:
    from core.inference import video_ltx25 as L
    CFG["venv_dir"] = L.ensure_text_encoder_sidecar(); W._activate_sidecar(CFG["venv_dir"])
import torch
from core.inference import diffusion_memory as dm, diffusion_minimax_h3_image_te_read as te_read, pinned_file_read as pfr, rocm_bf16
R["versions"] = {"torch": torch.__version__, "hip": getattr(torch.version, "hip", None), "cpus": os.cpu_count(), "threads": torch.get_num_threads(), "ram_gib": round(psutil.virtual_memory().total / 2**30, 1), "platform": sys.platform}
if TINY:
    from safetensors import safe_open; from safetensors.torch import save_file
    FILE = os.path.join(tempfile.mkdtemp(), "te.safetensors"); torch.manual_seed(0)
    save_file({f"w{i}": torch.randint(-128, 127, (2048, 8192), dtype = torch.int8) for i in range(12)}, FILE)
    def load():
        h = safe_open(FILE, framework = "pt"); m = torch.nn.Module(); m.layers = torch.nn.ModuleList()
        for i in range(12):
            x = torch.nn.Module(); x.weight = torch.nn.Parameter(h.get_tensor(f"w{i}"), requires_grad = False); m.layers.append(x)
        return None, m, {}
else:
    from huggingface_hub import hf_hub_download
    spec = {"repo": L.LTX25_TE_HOSTED_REPO, "filename": L.LTX25_TE_HOSTED_FILE, "base": L.LTX25_TE_HOSTED_BASE}
    FILE = os.path.realpath(hf_hub_download(spec["repo"], spec["filename"], token = False))
    def load():
        c = {**CFG, "te_prequant": dict(spec)}; W._bind_device(c); t, m = W._load(c); assert c.get("_te_source") == "hosted", c.get("_te_source"); return t, m, c
SIZE = os.path.getsize(FILE); R["file_gib"] = round(SIZE / 2**30, 2)

# ---- the file out of the page cache
def cached():
    """share of the file in the page cache (Linux), None elsewhere"""
    if not LINUX: return None
    libc = ctypes.CDLL(None, use_errno = True); libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    with open(FILE, "rb") as f, contextlib.closing(mmap.mmap(f.fileno(), SIZE, flags = mmap.MAP_PRIVATE, prot = mmap.PROT_READ | mmap.PROT_WRITE)) as m:
        a = ctypes.c_char.from_buffer(m); n = -(-SIZE // 4096); v = (ctypes.c_ubyte * n)(); rc = libc.mincore(ctypes.addressof(a), SIZE, v); del a
    return round(sum(x & 1 for x in bytes(v)[::64]) / len(bytes(v)[::64]), 4) if rc == 0 else None
def cold():
    gc.collect()
    if LINUX:
        libc = ctypes.CDLL(None, use_errno = True); libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]; ino = str(os.stat(FILE).st_ino)
        for line in open("/proc/self/maps"):
            f = line.split(None, 5)
            if len(f) == 6 and f[4] == ino:
                lo, hi = (int(x, 16) for x in f[0].split("-")); libc.madvise(lo, hi - lo, 4)
        fd = os.open(FILE, os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
    elif WIN:
        k = ctypes.WinDLL("kernel32", use_last_error = True); k.CreateFileW.restype = ctypes.c_void_p
        k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]; k.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k.CreateFileW(FILE, 0x80000000, 7, None, 3, 0x20000000, None)      # opening without buffering drops the file's cached pages
        if h not in (None, ctypes.c_void_p(-1).value): k.CloseHandle(h)
        else: R["notes"].append(f"no unbuffered open: {ctypes.get_last_error()}")
    return cached()
def fresh_copy():
    """Windows keeps the pages of a file that was mapped once: each run gets a new copy of the file, written past the cache, so no byte of it is in RAM."""
    k = ctypes.WinDLL("kernel32", use_last_error = True); k.CreateFileW.restype = ctypes.c_void_p; k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    k.WriteFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.c_void_p]; k.CloseHandle.argtypes = [ctypes.c_void_p]
    d = os.path.join(os.path.dirname(FILE), "r27p_copy"); os.makedirs(d, exist_ok = True)
    for x in os.listdir(d):
        try: os.remove(os.path.join(d, x))
        except OSError as e: R["notes"].append(f"left {x}: {e}")
    to = os.path.join(d, f"te_{len(R['runs'])}.safetensors"); B = 32 << 20; h = k.CreateFileW(to, 0x40000000, 0, None, 2, 0x20000000 | 0x80000000, None); assert h != ctypes.c_void_p(-1).value, ctypes.get_last_error()
    with open(FILE, "rb", buffering = 0) as f, contextlib.closing(mmap.mmap(-1, B)) as m:
        view, n = memoryview(m), ctypes.c_ulong(); c = ctypes.c_char.from_buffer(m)
        while True:
            got = 0
            while got < B and (x := f.readinto(view[got:])): got += x
            if not got: break
            assert k.WriteFile(h, ctypes.addressof(c), -(-got // 4096) * 4096, ctypes.byref(n), None), ctypes.get_last_error()
            if got < B: break
        del c; view.release()
    k.CloseHandle(h); os.truncate(to, SIZE); spec["mirror_path"] = to
def disk():
    try: return psutil.disk_io_counters().read_bytes
    except Exception: return None
class Low:
    """lowest free RAM while it runs, in MiB"""
    def __enter__(s):
        s.low, s.on = psutil.virtual_memory().available, True
        def go():
            while s.on: s.low = min(s.low, psutil.virtual_memory().available); time.sleep(.05)
        s.t = threading.Thread(target = go, daemon = True); s.t.start(); return s
    def __exit__(s, *a): s.on = False; s.t.join()

def disk_test():
    """2 GiB per way, read past the cache: one reader, four readers (what the change relies on)"""
    if not LINUX: return
    from concurrent.futures import ThreadPoolExecutor
    B, part = 8 << 20, min(2 << 30, SIZE // 4 // (8 << 20) * (8 << 20)); out = {}
    def rd(o):
        fd = os.open(FILE, os.O_RDONLY | os.O_DIRECT)
        try:
            with contextlib.closing(mmap.mmap(-1, B)) as b: return os.preadv(fd, [b], o)
        finally: os.close(fd)
    for k, (n, name) in enumerate(((1, "1"), (4, "4"), (4, "4b"), (1, "1b"))):
        cold(); t = time.perf_counter()
        with ThreadPoolExecutor(n) as p: got = sum(p.map(rd, range(k * part, (k + 1) * part, B)))
        out[name] = round(got / 2**20 / (time.perf_counter() - t))
    R["direct_mib_s"] = out; say("disk", out)

def copy_run(arm, check = False):
    """What the encoder process does before the first encode on a card with its own memory: Studio's own functions."""
    from core.inference.diffusion_te_embed_host import keep_on_host
    os.environ["UNSLOTH_LTX25_TE_READ_AHEAD"] = "0" if arm.startswith("off") else "1"
    dm._FAST_PIN_THREADS = int(arm[3:]) if arm.startswith("on:") else THREADS
    gc.collect(); new = WIN and not TINY and not arm.endswith("cached"); (fresh_copy() if new else None if TINY else spec.pop("mirror_path", None)); t = time.perf_counter(); _t, m, _c = load(); r = {"arm": arm, "new_copy": new, "load_s": round(time.perf_counter() - t, 2)}
    if not TINY: r["kept_mib"] = keep_on_host(m) >> 20
    r["cached_before"] = None if arm.endswith("cached") or WIN else cold(); W._FILE["pace"] = None
    if arm.endswith("cached"):
        with open(FILE, "rb", buffering = 0) as f:
            b = bytearray(64 << 20)
            while f.readinto(b): pass
    rss, d = psutil.Process().memory_info().rss, disk()
    with Low() as low:
        t = time.perf_counter()
        with W._file_reads(m, True):
            done = W._own_host_copy(m); r["s"] = round(time.perf_counter() - t, 3); r["pace"] = str(W._FILE["reader"].pace) if W._FILE["reader"] else "no reader"
    r.update(all_copied = bool(done), copied_mib = W._owned_bytes(m) >> 20, mib_s = round((W._owned_bytes(m) >> 20) / r["s"]), low_free_mib = low.low >> 20, rss_plus_mib = (psutil.Process().memory_info().rss - rss) >> 20)
    if d is not None: r["disk_read_mib"] = (disk() - d) >> 20
    if check:
        _t, n, _c = load(); r["same_bytes"] = all(torch.equal(a, b) for a, b in zip(m.parameters(), n.parameters())); del n
    del m; gc.collect(); R["runs"].append(r); say(r); save()

PROMPTS = ["A red fox walks through fresh snow at dawn, soft golden light, the camera follows slowly.", "Rain falls on a quiet harbour at night, lamps reflect on wet stones, a boat engine hums.",
           "A potter shapes a tall vase on a spinning wheel, close up of wet hands, warm workshop light."]
def prompts_run(arms):
    """The Ryzen AI way: the weights stay file pages, each decoder layer is copied to the card while it runs."""
    want = {}
    real_open, real_avail, real_ring, real_enabled, real_wanted = W._open_read_ahead, dm._available_system_memory_mib, dm.registered_pinned_empty, pfr.pin_file_read_enabled, te_read.wanted
    def short(*a):      # a PC whose page cache cannot hold the encoder
        dm._available_system_memory_mib = lambda: 4096
        try: real_open(*a)
        finally: dm._available_system_memory_mib = real_avail
    def ring(n, fill = None):
        got = real_ring(n, fill); R["ring"] = "page-locked" if got is not None else "plain"; return got if got is not None else torch.zeros(n, dtype = torch.uint8)
    for arm in arms:
        if left() < 60: R["notes"].append(f"no time for {arm}"); break
        on = arm == "on"; os.environ["UNSLOTH_ROCM_SHARED_MAPPING"] = "0" if on else ""; os.environ["UNSLOTH_LTX25_TE_ROCM_BOUNCE"] = "1" if arm == "bounce" else "0" if arm == "direct" else ""
        W._open_read_ahead, dm.registered_pinned_empty = (short, ring) if on else (real_open, real_ring); pfr.pin_file_read_enabled = (lambda: True) if on else real_enabled; te_read.wanted = (lambda _d: True) if on else real_wanted
        gc.collect(); torch.cuda.empty_cache(); t = time.perf_counter(); tok, m, c = load(); say(arm, "loaded", round(time.perf_counter() - t, 1), "s")
        for i, p in enumerate(PROMPTS):
            was = cold(); d = disk(); W._FILE["pace"] = None if i == 0 else W._FILE["pace"]
            with Low() as low:
                t = time.perf_counter(); e, k, dev = W._encode_on(tok, m, c, [p], 1024); s = time.perf_counter() - t
            e = e if isinstance(e, torch.Tensor) else e[0]; r = {"arm": arm, "prompt": i, "s": round(s, 3), "device": dev, "cached_before": was, "cached_after": cached(), "ahead_mib": W._FILE["ahead_bytes"] >> 20, "bounced_mib": W._BOUNCED["bytes"] >> 20, "low_free_mib": low.low >> 20, "streamed": bool(c.get("_streamed")), "own_mib": W._owned_bytes(m) >> 20}
            if d is not None: r["disk_read_mib"] = (disk() - d) >> 20
            if i in want: r["same_embeds"] = torch.equal(want[i], e)
            else: want[i] = e.clone()
            t = time.perf_counter(); W._encode_on(tok, m, c, [p], 1024); r["again_s"] = round(time.perf_counter() - t, 3)
            R["runs"].append(r); say(r); save()
        del m, tok, c

THREADS = dm._FAST_PIN_THREADS
try:
    if WHAT == "copy":
        rocm_bf16.is_rocm_torch = lambda *_a: False; W._discrete_card = lambda _d: True      # the NVIDIA path: nothing here touches the card
        disk_test(); save()
        for i, arm in enumerate(["off", "on", "on", "off", "off", "on", "on:4", "on:16", "off cached", "on cached"]):
            if left() < 60: R["notes"].append(f"no time for {arm}"); break
            copy_run(arm, check = i == 1)
    else: prompts_run(["direct", "bounce", "on", "on", "bounce", "direct"])      # bounce = what a PC short of RAM does today
    R["done"] = True
except BaseException as e:  # noqa: BLE001
    R["errors"].append(f"{type(e).__name__}: {e}"[:800]); traceback.print_exc()
by = {}
for r in R["runs"]: by.setdefault(r["arm"], []).append(r["s"])
R["median_s"] = {k: round(statistics.median(v), 2) for k, v in by.items()}; R["total_s"] = round(time.time() - T0); save(); say(json.dumps(R["median_s"]))
