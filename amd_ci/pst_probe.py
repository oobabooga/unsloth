"""No model: does page-locked memory make new allocations slow, and through which kernel path?
usage: probe.py MODE[,MODE..] [--avail 6,2,0.7] [--api cuda|hip|none|mlock]   (one child process per mode)"""
import argparse, ctypes, json, mmap, os, platform, resource, subprocess, sys, threading, time
import numpy as np
LIBC = ctypes.CDLL(None, use_errno=True)
LIBC.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
LIBC.mmap.restype = ctypes.c_void_p; LIBC.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
G = 1 << 30
KEYS = ("pgscan_direct", "pgsteal_direct", "pgscan_kswapd", "compact_stall", "compact_fail", "compact_success", "compact_migrate_scanned", "compact_free_scanned", "compact_isolated", "thp_fault_alloc", "thp_fault_fallback", "pgmigrate_success", "pgmigrate_fail", "allocstall_normal", "allocstall_movable", "pgmajfault", "pgfault")


def rd(p):
    try: return open(p).read().strip()
    except OSError as e: return f"<{e.strerror}>"
def meminfo(): return {l.split(":")[0]: int(l.split()[1]) / (1 << 20) for l in open("/proc/meminfo") if "kB" in l}
def vm():
    v = dict(l.split() for l in open("/proc/vmstat")); return {k: int(v[k]) for k in KEYS if k in v}


def host():
    print("HOST", json.dumps({"uname": platform.release(), "cpu": os.cpu_count(), "uid": os.getuid(), "numpy": np.__version__, "libc": platform.libc_ver(), "memlock": resource.getrlimit(resource.RLIMIT_MEMLOCK),
        "mem": {k: round(v, 2) for k, v in meminfo().items() if k in ("MemTotal", "MemFree", "MemAvailable", "SwapTotal", "SwapFree", "Unevictable", "Mlocked")},
        **{p.rsplit("/", 1)[1] if "cgroup" not in p else p: rd(p)[:200] for p in ("/sys/kernel/mm/transparent_hugepage/enabled", "/sys/kernel/mm/transparent_hugepage/defrag", "/proc/sys/vm/compaction_proactiveness", "/proc/sys/vm/compact_unevictable_allowed", "/proc/sys/vm/min_free_kbytes", "/proc/sys/vm/watermark_scale_factor", "/proc/sys/vm/overcommit_memory", "/proc/sys/vm/swappiness",
        "/proc/self/cgroup", "/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.high", "/sys/fs/cgroup/memory/memory.limit_in_bytes")}}), flush=True)


class Pin:
    def __init__(self, api):
        self.api = api
        if api == "cuda":
            c = self.c = ctypes.CDLL("libcuda.so.1"); ctx = ctypes.c_void_p(); d = ctypes.c_int()
            assert c.cuInit(0) == 0 and c.cuDeviceGet(ctypes.byref(d), 0) == 0 and c.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), d) == 0 and c.cuCtxSetCurrent(ctx) == 0
            self.f = c.cuMemHostRegister_v2
        elif api == "hip":
            for n in ("libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6", "/opt/rocm/lib/libamdhip64.so"):
                try: self.c = ctypes.CDLL(n); break
                except OSError: pass
            self.f = self.c.hipHostRegister
        elif api == "uring":  # registered io_uring buffers: the same long-term page pin as a GPU driver's, without a GPU
            LIBC.mmap(None, 4096, 0, 0x22, -1, 0); LIBC.syscall.restype = ctypes.c_long; self.rings = []
        if api in ("cuda", "hip"): self.f.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    def __call__(self, p, n, ro):
        if self.api == "none": return 0
        if self.api == "mlock": return LIBC.mlock(p, n) and ctypes.get_errno()
        if self.api == "uring":
            fd = LIBC.syscall(425, 1, ctypes.create_string_buffer(120)); assert fd >= 0, ("io_uring_setup", ctypes.get_errno())
            self.rings.append(fd); return LIBC.syscall(427, fd, 0, (ctypes.c_ulong * 2)(p, n), 1) and ctypes.get_errno()
        rc = self.f(p, n, 0)
        return self.f(p, n, 8) if rc and ro else rc


def toggles():
    m = np._core.multiarray if hasattr(np, "_core") else np.core.multiarray
    def st(huge, thp_off): m._set_madvise_hugepage(huge); LIBC.prctl(41, int(thp_off), 0, 0, 0)
    return {"today": lambda: st(True, False), "np_nohuge": lambda: st(False, False), "thp_off": lambda: st(True, True)}


def cases():
    pic = np.zeros((2048, 2048, 3), np.uint8); clip = np.zeros((124, 544, 960, 3), np.uint8)
    def small():
        for _ in range(200): np.empty(1 << 20, np.uint8).fill(1)
    def raw():  # malloc'd 50 MB without madvise: what torch and Pillow do
        b = mmap.mmap(-1, 50 << 20); np.frombuffer(b, np.uint8).fill(1)
    d = {"float50": lambda: pic.astype(np.float32), "small200x1M": small, "clip194": lambda: clip.copy(), "plain_mmap50": raw}
    try:
        import torch; d["torch50"] = lambda: torch.from_numpy(pic).float()
    except ImportError: pass
    try:
        from PIL import Image; im = Image.fromarray(pic); d["pillow4096"] = lambda: im.resize((4096, 4096), Image.NEAREST)
    except ImportError: pass
    return d


STACKS = {}
def sampler(tid, stop):
    while not stop.is_set():
        s = rd(f"/proc/self/task/{tid}/stack")
        k = " < ".join(x.split()[-1].split("+")[0] for x in s.splitlines()[:9]) if s[:1] == "[" else s[:60]
        if k: STACKS[k] = STACKS.get(k, 0) + 1
        time.sleep(0.01)


def measure(tag, reps):
    T, C = toggles(), cases(); m = meminfo()
    print("MEM", tag, json.dumps({k: round(m[k], 2) for k in ("MemFree", "MemAvailable", "Cached", "AnonPages", "Mlocked", "Unevictable", "AnonHugePages")}), "buddy", " | ".join(" ".join(l.split()[3:]) for l in rd("/proc/buddyinfo").splitlines()), flush=True)
    order = list(T) + list(T)[::-1]
    for name, fn in C.items():
        for arm in (order * reps):
            T[arm](); a, r0, t = vm(), resource.getrusage(resource.RUSAGE_THREAD), time.perf_counter(); fn()
            w = time.perf_counter() - t; r1, b = resource.getrusage(resource.RUSAGE_THREAD), vm()
            print("ROW", json.dumps({"tag": tag, "case": name, "arm": arm, "wall": round(w, 4), "user": round(r1.ru_utime - r0.ru_utime, 4), "sys": round(r1.ru_stime - r0.ru_stime, 4), "vm": {k: b[k] - a[k] for k in a if b[k] != a[k]}}), flush=True)
    T["today"]()


def child(mode, api, avails, reps, path, slab):
    try: open("/proc/self/oom_score_adj", "w").write("1000")
    except OSError: pass
    pin = Pin(api); keep, off, stop = [], 0, threading.Event()
    threading.Thread(target=sampler, args=(threading.get_native_id(), stop), daemon=True).start()
    measure(f"{mode}/{api}/empty", 1)
    size = os.path.getsize(path) if mode in ("private", "shared", "privrw") else 0; fd = os.open(path, os.O_RDONLY) if size else -1
    avail0 = meminfo()["MemAvailable"]
    for target in avails:
        t = time.time()
        while (meminfo()["MemAvailable"] if mode.startswith(("anon", "shmem")) else avail0 - len(keep) * slab / G) > target + slab / G:
            if mode in ("anon", "anonhuge", "shmem"):  # shmem = python mmap.mmap(-1, n), what Studio pins
                p = LIBC.mmap(None, slab, 3, 0x21 if mode == "shmem" else 0x22, -1, 0)
                if mode == "anonhuge": LIBC.madvise(p, slab, 14)
                ctypes.memset(p, 1, slab)
            else:
                if off + slab > size: print("file used up", off / G); break
                p = LIBC.mmap(None, slab, 3 if mode == "privrw" else 1, 1 if mode == "shared" else 2, fd, off); off += slab
                assert p not in (None, 2**64 - 1), ctypes.get_errno()
                LIBC.madvise(p, slab, 3); np.frombuffer((ctypes.c_char * slab).from_address(p), np.uint8)[::4096].max()
            rc = pin(p, slab, mode in ("private", "shared"))
            if rc: print("PIN rc", mode, rc, "after", len(keep), flush=True); return
            keep.append(p)
        # the rest of the RAM holds clean file cache, as on a host that has just read a checkpoint
        with open(path + ".cache", "rb", buffering=0) as f:
            while f.read(1 << 24): pass
        print(f"HELD {mode}/{api} {len(keep) * slab / G:.1f} GB for avail {target} in {time.time() - t:.0f}s", flush=True)
        measure(f"{mode}/{api}/avail{target}", reps)
    stop.set()
    print("STACKS", json.dumps(sorted(STACKS.items(), key=lambda x: -x[1])[:12]), flush=True); os._exit(0)


def main():
    a = argparse.ArgumentParser(); a.add_argument("modes"); a.add_argument("--avail", default="6,2,0.8"); a.add_argument("--reps", type=int, default=1); a.add_argument("--dir", default="/tmp"); a.add_argument("--child", action="store_true"); a.add_argument("--slab", type=int, default=512)
    a.add_argument("--lib"); x = a.parse_args(); path = os.path.join(x.dir, "pinprobe.bin")
    if x.child: m, api = x.modes.split(":"); return child(m, api, [float(v) for v in x.avail.split(",")], x.reps, path, x.slab << 20)
    host(); mi = meminfo(); modes = x.modes.split(","); need = mi["MemAvailable"] + 1 if any(not m.startswith(("anon", "shmem")) for m in modes) else 0
    buf = np.random.default_rng(0).integers(0, 256, 64 << 20, np.uint8).tobytes(); t = time.time()
    for p, n in ((path, need), (path + ".cache", 8)):
        with open(p, "wb", buffering=0) as f:
            for _ in range(int(n * 16)): f.write(buf)
            os.fsync(f.fileno())
    print(f"files {need:.0f} GB in {time.time() - t:.0f}s", flush=True)
    for m in modes:
        t = time.time(); r = subprocess.run([sys.executable, "-u", __file__, m, "--child", "--avail", x.avail, "--reps", str(x.reps), "--dir", x.dir, "--slab", str(x.slab)], timeout=1500); print("CHILD", m, "rc", r.returncode, f"{time.time() - t:.0f}s", flush=True)
    for p in (path, path + ".cache"): os.remove(p)
if __name__ == "__main__": main()
