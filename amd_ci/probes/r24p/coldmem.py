"""Windows memory state before a load: read it, fill the file cache, empty it, or take and free memory. Test machines only.
usage: coldmem.py state | purge | balloon GB | fill JUNKDIR WRITE_GB [READ_PATH ...]   (prints one JSON line)"""
import ctypes as C, json, os, subprocess, sys, threading, time
from ctypes import wintypes as WT
G = 2**30
nt = C.WinDLL("ntdll"); k32 = C.WinDLL("kernel32", use_last_error=True); adv = C.WinDLL("advapi32", use_last_error=True)
k32.GetCurrentProcess.restype = WT.HANDLE
nt.NtQuerySystemInformation.argtypes = [C.c_ulong, C.c_void_p, C.c_ulong, C.POINTER(C.c_ulong)]; nt.NtQuerySystemInformation.restype = C.c_ulong
nt.NtSetSystemInformation.argtypes = [C.c_ulong, C.c_void_p, C.c_ulong]; nt.NtSetSystemInformation.restype = C.c_ulong
class LUID(C.Structure): _fields_ = [("lo", WT.DWORD), ("hi", C.c_long)]
class TP(C.Structure): _fields_ = [("n", WT.DWORD), ("luid", LUID), ("attr", WT.DWORD)]
class MS(C.Structure): _fields_ = [("len", WT.DWORD), ("load", WT.DWORD)] + [(n, C.c_ulonglong) for n in ("total", "avail", "ptotal", "pavail", "vtotal", "vavail", "ext")]
class ML(C.Structure): _fields_ = [("zero", C.c_size_t), ("free", C.c_size_t), ("modified", C.c_size_t), ("modnowrite", C.c_size_t), ("bad", C.c_size_t), ("prio", C.c_size_t * 8), ("rep", C.c_size_t * 8), ("modpf", C.c_size_t)]
class SF(C.Structure): _fields_ = [("ver", C.c_ulong), ("magic", C.c_ulong), ("cls", C.c_ulong), ("data", C.c_void_p), ("length", C.c_ulong)]

def priv(name):
    tok = WT.HANDLE(); adv.OpenProcessToken.argtypes = [WT.HANDLE, WT.DWORD, C.POINTER(WT.HANDLE)]
    if not adv.OpenProcessToken(k32.GetCurrentProcess(), 0x28, C.byref(tok)): return False
    tp = TP(n=1, attr=2)
    if not adv.LookupPrivilegeValueW(None, name, C.byref(tp.luid)): return False
    adv.AdjustTokenPrivileges.argtypes = [WT.HANDLE, WT.BOOL, C.POINTER(TP), WT.DWORD, C.c_void_p, C.c_void_p]
    C.set_last_error(0); adv.AdjustTokenPrivileges(tok, False, C.byref(tp), 0, None, None)
    return C.get_last_error() == 0
PRIV = {n: priv(n) for n in ("SeProfileSingleProcessPrivilege", "SeDebugPrivilege", "SeIncreaseQuotaPrivilege")}

def lists():
    m = ML(); n = C.c_ulong(); st = nt.NtQuerySystemInformation(80, C.byref(m), C.sizeof(m), C.byref(n))
    if st: return {"lists_error": hex(st)}
    f = lambda p: round(p * 4096 / G, 2)
    return {"zero_gib": f(m.zero), "free_gib": f(m.free), "modified_gib": f(m.modified + m.modnowrite), "standby_gib": f(sum(m.prio)), "standby_prio_gib": [f(x) for x in m.prio]}

def superfetch(cls, buf, size):
    s = SF(45, 0x6B756843, cls, C.addressof(buf), size); n = C.c_ulong()
    return nt.NtQuerySystemInformation(79, C.byref(s), C.sizeof(s), C.byref(n)), n.value

def ranges():
    size = 65536; buf = C.create_string_buffer(size)
    C.c_ulong.from_buffer(buf, 0).value = 2; st, _ = superfetch(17, buf, size)
    if st == 0: n, off = C.c_ulong.from_buffer(buf, 8).value, 16
    else:
        C.memset(buf, 0, size); C.c_ulong.from_buffer(buf, 0).value = 1; st, _ = superfetch(17, buf, size)
        if st: return hex(st)
        n, off = C.c_ulong.from_buffer(buf, 4).value, 8
    return [(C.c_ulonglong.from_buffer(buf, off + 16 * i).value, C.c_ulonglong.from_buffer(buf, off + 16 * i + 8).value) for i in range(n)]

def contiguity():
    """Read only: how much of the free memory, and of free + standby, lies in whole 2 MiB and 64 KiB blocks."""
    import numpy as np
    t0 = time.perf_counter(); rr = ranges()
    if isinstance(rr, str): return {"pfn_error": "ranges " + rr}
    chunk = 512 * 256; head = 16 + 176; size = head + 24 * chunk; buf = C.create_string_buffer(size); a = np.frombuffer(buf, dtype=np.uint64)
    cnt = np.zeros(8, dtype=np.int64); ok = {(k, b): 0 for k in ("free", "avail") for b in (16, 512)}; runs = []; errs = 0
    for base, n in rr:
        lo = (base + 511) // 512 * 512
        for p in range(lo, base + n, chunk):
            m = min(chunk, (base + n - p) // 512 * 512)
            if m <= 0: break
            C.memset(buf, 0, head); C.c_ulong.from_buffer(buf, 0).value = 1; C.c_ulong.from_buffer(buf, 4).value = 1; C.c_ulonglong.from_buffer(buf, 8).value = m
            x = a[head // 8: head // 8 + 3 * m].reshape(m, 3); x[:] = 0; x[:, 1] = np.arange(p, p + m, dtype=np.uint64)
            st, _ = superfetch(6, buf, head + 24 * m)
            if st: errs += 1; last = hex(st); continue
            ld = ((x[:, 0] >> np.uint64(4)) & np.uint64(7)).astype(np.int64); cnt += np.bincount(ld, minlength=8)
            for k, y in (("free", ld <= 1), ("avail", ld <= 2)):
                for b in (16, 512): ok[k, b] += int(y.reshape(-1, b).all(1).sum()) * b
    f = lambda p: round(float(p) * 4096 / G, 2)
    out = {"pfn_gib": {n: f(c) for n, c in zip(("zero", "free", "standby", "modified", "modnowrite", "bad", "active", "transition"), cnt)}, "free_in_2m_gib": f(ok["free", 512]), "free_in_64k_gib": f(ok["free", 16]),
           "avail_in_2m_gib": f(ok["avail", 512]), "avail_in_64k_gib": f(ok["avail", 16]), "pfn_s": round(time.perf_counter() - t0, 2)}
    if errs: out["pfn_error"] = f"{errs} chunks, last {last}"
    return out

def counters():
    q = [r"\GPU Adapter Memory(*)\Dedicated Usage", r"\GPU Adapter Memory(*)\Shared Usage", r"\GPU Adapter Memory(*)\Total Committed", r"\Processor Information(_Total)\% Processor Performance", r"\Processor(_Total)\% Processor Time", r"\Process(MsMpEng)\% Processor Time", r"\PhysicalDisk(_Total)\Disk Bytes/sec"]
    try:
        o = subprocess.run(["typeperf", *q, "-sc", "1"], capture_output=True, text=True, timeout=60).stdout; import csv
        rows = [r for r in csv.reader(l for l in o.splitlines() if l.startswith('"'))]; out = {}
        for h, v in zip(rows[0][1:], rows[1][1:]):
            k = h.split("\\")[-2].split("(")[0] + "/" + h.split("\\")[-1] + (" MsMpEng" if "MsMpEng" in h else "")
            try: out[k] = round(out.get(k, 0) + float(v), 1)
            except ValueError: pass
        return {k: (round(v / G, 3) if "GPU Adapter" in k else v) for k, v in out.items()}
    except Exception as e: return {"error": repr(e)[:200]}

def state(full=True):
    m = MS(len=C.sizeof(MS)); k32.GlobalMemoryStatusEx(C.byref(m)); out = {"total_gib": round(m.total / G, 2), "available_gib": round(m.avail / G, 2), "commit_free_gib": round(m.pavail / G, 2), "uptime_h": round(k32.GetTickCount64() / 3.6e6, 2) if setattr(k32.GetTickCount64, "restype", C.c_ulonglong) is None else None, **lists()}
    if full:
        try: out.update(contiguity())
        except Exception as e: out["pfn_error"] = repr(e)[:300]
        out["counters"] = counters()
    return out

def purge():
    c = C.c_int(4); st = nt.NtSetSystemInformation(80, C.byref(c), 4); return {"purge": hex(st)}

def balloon(gb):
    k32.VirtualAlloc.restype = C.c_void_p; k32.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, WT.DWORD, WT.DWORD]
    t = time.perf_counter(); n = int(gb * 4); ps = [k32.VirtualAlloc(None, G // 4, 0x3000, 4) for _ in range(n)]; good = [p for p in ps if p]
    def w(i):
        for p in good[i::8]: C.memset(p, 1, G // 4)
    th = [threading.Thread(target=w, args=(i,)) for i in range(8)]; [x.start() for x in th]; [x.join() for x in th]
    return {"balloon_gib": len(good) / 4, "balloon_s": round(time.perf_counter() - t, 2)}      # freed when this process ends

def drop(patterns):
    """Takes the files' pages out of the file cache without rights: Windows drops them when a file is opened unbuffered. The pages go to the free list, nothing is written."""
    import glob
    k32.CreateFileW.restype = WT.HANDLE; k32.CreateFileW.argtypes = [WT.LPCWSTR, WT.DWORD, WT.DWORD, C.c_void_p, WT.DWORD, WT.DWORD, WT.HANDLE]; k32.CloseHandle.argtypes = [WT.HANDLE]
    files = sorted({os.path.realpath(f) for q in patterns for f in (glob.glob(q + "/**/*", recursive=True) if os.path.isdir(q) else glob.glob(q)) if os.path.isfile(f) and os.path.getsize(f) > 50 << 20}); t = time.perf_counter(); bad = 0
    for f in files:
        h = k32.CreateFileW(f, 0x80000000, 7, None, 3, 0x20000000, None)
        if h in (None, C.c_void_p(-1).value): bad += 1
        else: k32.CloseHandle(h)
    return {"dropped": len(files), "drop_failed": bad, "drop_gib": round(sum(map(os.path.getsize, files)) / G, 1), "drop_s": round(time.perf_counter() - t, 3)}

def touch(gb, threads=8):
    """Like balloon, but one byte per page: Windows has to clear and hand over the page, more is not needed."""
    import numpy as np
    k32.VirtualAlloc.restype = C.c_void_p; k32.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, WT.DWORD, WT.DWORD]; k32.VirtualFree.argtypes = [C.c_void_p, C.c_size_t, WT.DWORD]
    t = time.perf_counter(); n = int(gb * 4); ps = [p for p in (k32.VirtualAlloc(None, G // 4, 0x3000, 4) for _ in range(n)) if p]
    def w(i):
        for p in ps[i::threads]: np.frombuffer((C.c_ubyte * (G // 4)).from_address(p), np.uint8)[::4096] = 1
    th = [threading.Thread(target=w, args=(i,)) for i in range(threads)]; [x.start() for x in th]; [x.join() for x in th]; t1 = time.perf_counter()
    for p in ps: k32.VirtualFree(p, 0, 0x8000)
    return {"touch_gib": len(ps) / 4, "threads": threads, "touch_s": round(t1 - t, 2), "free_s": round(time.perf_counter() - t1, 2)}

def fill(junk, gb, paths, chunk=1 << 20, workers=16):
    """What a download leaves behind: many files written side by side, then the model's own files read once."""
    import shutil
    os.makedirs(junk, exist_ok=True); free = shutil.disk_usage(junk).free / G; t = time.perf_counter(); out = {"disk_free_gib": round(free, 1)}
    have = sum(os.path.getsize(os.path.join(junk, f)) for f in os.listdir(junk)) / G; block = os.urandom(chunk); per = int(gb * G / workers) // chunk
    def wr(i):
        p = os.path.join(junk, f"j{i:02d}.bin")
        if os.path.exists(p) and os.path.getsize(p) == per * chunk:
            with open(p, "rb", buffering=0) as f:
                b = bytearray(chunk)
                while f.readinto(b): pass
            return
        with open(p, "wb", buffering=0) as f:
            for _ in range(per): f.write(block)
    if have < gb * .98 and free - (gb - have) < 25: out["fill_skipped_write"] = True
    else:
        th = [threading.Thread(target=wr, args=(i,)) for i in range(workers)]; [x.start() for x in th]; [x.join() for x in th]
    out["write_s"] = round(time.perf_counter() - t, 1); t = time.perf_counter(); files = []
    for p in paths:
        files += [os.path.join(d, f) for d, _, ff in os.walk(p) for f in ff if f.endswith(".safetensors")] if os.path.isdir(p) else [p]
    files = sorted({os.path.realpath(f) for f in files}); it = iter(files); lock = threading.Lock(); tot = [0]
    def rd():
        b = bytearray(8 << 20)
        while True:
            with lock: p = next(it, None)
            if p is None: return
            with open(p, "rb", buffering=0) as f:
                while (n := f.readinto(b)): tot[0] += n
    th = [threading.Thread(target=rd) for _ in range(4)]; [x.start() for x in th]; [x.join() for x in th]
    out.update(read_files=len(files), read_gib=round(tot[0] / G, 1), read_s=round(time.perf_counter() - t, 1)); return out

def rewrite(pattern):
    """Every weight file of the model written anew, as a download leaves it: new file, never opened since."""
    import glob, shutil
    t = time.perf_counter(); files = sorted({os.path.realpath(f) for d in glob.glob(pattern) for f in glob.glob(os.path.join(d, "blobs", "*")) if os.path.getsize(f) > 50 << 20}); it = iter(files); lock = threading.Lock(); err = []
    def go():
        b = bytearray(8 << 20); mv = memoryview(b)
        while True:
            with lock: p = next(it, None)
            if p is None: return
            q = p + ".new"
            try:
                with open(p, "rb", buffering=0) as f, open(q, "wb", buffering=0) as g:
                    while (n := f.readinto(b)): g.write(mv[:n])
                os.replace(q, p)
            except Exception as e:
                err.append(repr(e)[:200])
                if os.path.exists(q): os.remove(q)
    size = sum(map(os.path.getsize, files)); th = [threading.Thread(target=go) for _ in range(3)]; [x.start() for x in th]; [x.join() for x in th]
    return {"rewritten": len(files), "gib": round(size / G, 1), "rewrite_s": round(time.perf_counter() - t, 1), "disk_free_gib": round(shutil.disk_usage(files[0]).free / G, 1) if files else None, "rewrite_errors": err}

if __name__ == "__main__":
    a = sys.argv[1:]; out = {"cmd": a[0], "admin": bool(C.windll.shell32.IsUserAnAdmin()), "priv": PRIV}
    try:
        if a[0] == "purge": out.update(purge()); time.sleep(3)
        elif a[0] == "balloon": out.update(balloon(float(a[1])))
        elif a[0] == "fill": out.update(fill(a[1], float(a[2]), a[3:]))
        elif a[0] == "drop": out.update(drop(a[1:]))
        elif a[0] == "touch": out.update(touch(float(a[1]), int(a[2]) if len(a) > 2 else 8))
        elif a[0] == "rewrite": out.update(rewrite(a[1]))
        out.update(state(full=a[0] == "state"))
    except Exception as e: out["error"] = repr(e)[:400]
    print("COLDMEM " + json.dumps(out), flush=True)
