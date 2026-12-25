#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""winmem.py: once per second memory of the PC and of one process (Windows; on Linux only a stand-in for dry runs), and the counters of typeperf (GPU dedicated / shared memory, paging, disk)."""
import csv, ctypes as C, glob, os, subprocess, threading, time
NT = os.name == "nt"; GB = 2**30


class MS(C.Structure): _fields_ = [("n", C.c_uint32), ("load", C.c_uint32)] + [(x, C.c_uint64) for x in ("total", "free", "climit", "cfree", "vt", "vf", "ve")]
class PM(C.Structure): _fields_ = [("cb", C.c_uint32), ("faults", C.c_uint32)] + [(x, C.c_size_t) for x in ("pws", "ws", "a", "b", "c", "d", "pf", "ppf", "priv")]
class IO(C.Structure): _fields_ = [(x, C.c_uint64) for x in ("ro", "wo", "oo", "rb", "wb", "ob")]


def pc():
    if not NT:
        m = {x.split(":")[0]: int(x.split()[1]) / 2**20 for x in open("/proc/meminfo") if ":" in x}; return {"ram_free": m["MemAvailable"], "commit_free": m["CommitLimit"] - m["Committed_AS"], "commit_limit": m["CommitLimit"]}
    m = MS(); m.n = C.sizeof(MS); C.windll.kernel32.GlobalMemoryStatusEx(C.byref(m)); return {"ram_free": m.free / GB, "commit_free": m.cfree / GB, "commit_limit": m.climit / GB}


def proc(p):
    """p: Popen or None (this process): working set, private bytes, page faults, bytes read, CPU seconds"""
    if not NT: return {"ws": 0, "priv": 0, "faults": 0, "read": 0, "cpu": 0}
    k = C.windll.kernel32; k.GetCurrentProcess.restype = C.c_void_p; h = C.c_void_p(int(p._handle) if p else k.GetCurrentProcess()); a = PM(); a.cb = C.sizeof(PM); k.K32GetProcessMemoryInfo(h, C.byref(a), a.cb); b = IO(); k.GetProcessIoCounters(h, C.byref(b)); t = [C.c_uint64() for _ in range(4)]; k.GetProcessTimes(h, *[C.byref(x) for x in t])
    return {"ws": a.ws / GB, "priv": a.priv / GB, "faults": a.faults, "read": b.rb / GB, "cpu": (t[2].value + t[3].value) / 1e7}


class Sampler:
    def __init__(s, p=None, dt=1.0): s.p, s.dt, s.R, s.on, s.t0 = p, dt, [], True, time.time(); s.th = threading.Thread(target=s.go, daemon=True); s.th.start()
    def go(s):
        while s.on:
            try: s.R.append(dict(t=round(time.time() - s.t0, 2), wall=time.time(), **pc(), **proc(s.p)))
            except Exception: pass  # noqa: BLE001
            time.sleep(s.dt)
    def stop(s): s.on = False; s.th.join(5); return s.R


CNT = {r"\GPU Adapter Memory(*)\Dedicated Usage": "gpu_ded", r"\GPU Adapter Memory(*)\Shared Usage": "gpu_shr", r"\GPU Adapter Memory(*)\Total Committed": "gpu_com", r"\Memory\Pages Output/sec": "pg_out", r"\Memory\Pages Input/sec": "pg_in", r"\Memory\Modified Page List Bytes": "modified", r"\Memory\Standby Cache Normal Priority Bytes": "standby", r"\Paging File(_Total)\% Usage": "pf_pct", r"\PhysicalDisk(_Total)\Disk Read Bytes/sec": "d_read", r"\PhysicalDisk(_Total)\Disk Write Bytes/sec": "d_write"}


class Perf:
    """typeperf in the background, one line per second into a .csv"""
    def __init__(s, f):
        s.f = f; s.p = None
        if NT:
            for x in glob.glob(f): os.remove(x)
            try:
                for inp in (subprocess.DEVNULL, None):
                    s.p = subprocess.Popen(["typeperf", *CNT, "-si", "1", "-y", "-f", "CSV", "-o", f], stdout=open(f + ".txt", "a"), stderr=subprocess.STDOUT, stdin=inp); time.sleep(6)
                    if s.p.poll() is None: break
            except OSError as x: open(f + ".txt", "w").write(repr(x))
    def stop(s):
        if s.p: s.p.kill(); s.p.wait()
    def rows(s):
        """[{wall, gpu_ded, ...}] with bytes in GiB; adapters summed"""
        o = []
        try: q = list(csv.reader(open(s.f, encoding="utf-8", errors="replace")))
        except OSError: return o
        if not q: return o
        names = [next((v for k, v in CNT.items() if h.lower().endswith(k.split("\\")[-1].lower()) and k.split("\\")[1].split("(")[0].lower() in h.lower()), None) for h in q[0]]
        for r in q[1:]:
            try: d = {"wall": time.mktime(time.strptime(r[0].split(".")[0], "%m/%d/%Y %H:%M:%S"))}
            except ValueError: continue
            for n, v in zip(names, r):
                if n:
                    try: d[n] = d.get(n, 0) + float(v) / (1 if n in ("pg_out", "pg_in", "pf_pct") else GB)
                    except ValueError: pass
            o.append(d)
        return o


def line(R, a, b, f="%.1f"):
    """first, lowest, highest, last of every column between the wall times a and b"""
    q = [r for r in R if a <= r["wall"] <= b]; o = {}
    for k in sorted({k for r in q for k in r} - {"t", "wall"}): v = [r[k] for r in q if k in r]; o[k] = [float(f % x) for x in (v[0], min(v), max(v), v[-1])]
    return o
