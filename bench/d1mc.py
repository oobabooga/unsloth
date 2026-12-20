#!/usr/bin/env python3
"""d1mc.py --work W: is the Windows gfx1151 HIP 'unspecified launch failure' (PAL failed to submit CMD! result:-5, the first
submission after the allocations) the WDDM GPU memory budget? DXGI QueryVideoMemoryInfo (budget / usage, local + non-local) and
the GPU memory perf counters sampled every second during each launch, plus discriminating launches on Inkling-2-Mini:
  S1M          Studio argv at -c 1048576 (fails in d1mb)
  S1M_q8kv     the same with q8_0 K/V (KV half the bytes): a budget limit passes, a context-indexed bug still fails
  bis_819200   Studio argv at -c 819200 (passes in d1mb)
  bis_819200_ballast  the same while a second llama-server (bare Inkling, -c 131072) holds GPU memory: a budget limit fails
  bare         no mmproj / drafter at 1M (passes in d1mb)
Public inputs only; no token.
"""
import argparse, ctypes, json, os, subprocess, sys, threading, time, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import i24596 as I  # noqa: E402
import m24612 as M  # noqa: E402
import d1m as D  # noqa: E402

log = I.log


class GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort), ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]


def guid(s):
    u = uuid.UUID(s); g = GUID(); g.Data1 = u.time_low; g.Data2 = u.time_mid; g.Data3 = u.time_hi_version
    for i, b in enumerate(u.bytes[8:]):
        g.Data4[i] = b
    return g


class QVMI(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64), ("AvailableForReservation", ctypes.c_uint64),
                ("CurrentReservation", ctypes.c_uint64)]


class DESC1(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint), ("SubSysId", ctypes.c_uint),
                ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t), ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t), ("LuidLow", ctypes.c_ulong), ("LuidHigh", ctypes.c_long), ("Flags", ctypes.c_uint)]


def vcall(obj, idx, restype, *argtypes):
    vt = ctypes.cast(ctypes.cast(obj, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
    return ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)(vt[idx])


class Dxgi:
    """AMD adapter (vendor 0x1002) as IDXGIAdapter3; q() -> (local, non-local) QueryVideoMemoryInfo of THIS process."""
    def __init__(s):
        s.ad = None; s.desc = {}
        f = ctypes.c_void_p()
        hr = ctypes.WinDLL("dxgi").CreateDXGIFactory1(ctypes.byref(guid("770aae78-f26f-4dba-a829-253c83d1b387")), ctypes.byref(f))
        if hr != 0:
            raise OSError("CreateDXGIFactory1 hr=%x" % (hr & 0xffffffff))
        i = 0
        while True:
            a = ctypes.c_void_p()
            if vcall(f, 12, ctypes.c_long, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(f, i, ctypes.byref(a)) != 0:
                break
            d = DESC1(); vcall(a, 10, ctypes.c_long, ctypes.POINTER(DESC1))(a, ctypes.byref(d))
            if d.VendorId == 0x1002:
                a3 = ctypes.c_void_p()
                hr = vcall(a, 0, ctypes.c_long, ctypes.POINTER(GUID), ctypes.POINTER(ctypes.c_void_p))(a, ctypes.byref(guid("645967a4-1392-4310-a798-8053ce3e93fd")), ctypes.byref(a3))
                if hr == 0:
                    s.ad = a3
                    s.desc = {"name": d.Description, "dedicated_video_mib": d.DedicatedVideoMemory >> 20, "dedicated_system_mib": d.DedicatedSystemMemory >> 20,
                              "shared_system_mib": d.SharedSystemMemory >> 20, "flags": d.Flags}
                    break
            i += 1
        if s.ad is None:
            raise OSError("no AMD IDXGIAdapter3")
        s.fn = vcall(s.ad, 14, ctypes.c_long, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(QVMI))

    def q(s):
        out = {}
        for nm, g in (("local", 0), ("nonlocal", 1)):
            m = QVMI(); hr = s.fn(s.ad, 0, g, ctypes.byref(m))
            out[nm] = {"budget_mib": m.Budget >> 20, "usage_mib": m.CurrentUsage >> 20, "avail_resv_mib": m.AvailableForReservation >> 20} if hr == 0 else {"hr": hr}
        return out


def mem_status():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_uint64), ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64), ("ullAvailPageFile", ctypes.c_uint64), ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64), ("ullAvailExtendedVirtual", ctypes.c_uint64)]
    m = MS(); m.dwLength = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {"avail_phys_mib": m.ullAvailPhys >> 20, "total_phys_mib": m.ullTotalPhys >> 20, "commit_total_mib": m.ullTotalPageFile >> 20,
            "commit_avail_mib": m.ullAvailPageFile >> 20}


class Sampler:
    def __init__(s, dx, path):
        s.dx, s.path, s.stop = dx, path, False
        s.ctr = subprocess.Popen(["powershell", "-NoProfile", "-Command",
                                  "Get-Counter -Counter '\\GPU Adapter Memory(*)\\Shared Usage','\\GPU Adapter Memory(*)\\Dedicated Usage',"
                                  "'\\GPU Adapter Memory(*)\\Total Committed','\\GPU Process Memory(*)\\Shared Usage','\\GPU Process Memory(*)\\Dedicated Usage'"
                                  " -SampleInterval 1 -Continuous | ForEach-Object { $_.CounterSamples | Where-Object { $_.CookedValue -gt 104857600 } |"
                                  " ForEach-Object { '{0}|{1}|{2:N0}' -f $_.Timestamp.ToString('HH:mm:ss'), $_.Path, ($_.CookedValue / 1MB) } }"],
                                 stdout=open(path + ".counters.tsv", "w", encoding="utf-8"), stderr=subprocess.STDOUT)
        s.t = threading.Thread(target=s.run, daemon=True); s.t.start()

    def run(s):
        with open(s.path, "w", encoding="utf-8") as f:
            while not s.stop:
                try:
                    f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "dxgi": s.dx.q() if s.dx else None, "mem": mem_status()}) + "\n"); f.flush()
                except Exception as e:  # noqa: BLE001
                    f.write(json.dumps({"err": str(e)}) + "\n")
                time.sleep(1)

    def close(s):
        s.stop = True; s.t.join(5)
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(s.ctr.pid)], capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="inkling")
    ap.add_argument("--budget-min", type=float, default=60)
    a = ap.parse_args()
    W = os.path.abspath(a.work); O = os.path.join(W, "out"); os.makedirs(O, exist_ok=True)
    key = "inkling"
    fut = __import__("concurrent.futures").futures.ThreadPoolExecutor(1).submit(M.get_model, W, key)
    u, sha = I.ASSETS["hip"]
    log(M.fetch_ro(u, os.path.join(W, "dl", os.path.basename(u)), sha))
    b = I.unpack(os.path.join(W, "dl", os.path.basename(u)), os.path.join(W, "bins", "hip"))
    I.probe("hip", b, O)
    dx = None
    try:
        dx = Dxgi(); log("DXGI", json.dumps(dx.desc), json.dumps(dx.q()), json.dumps(mem_status()))
    except Exception as e:  # noqa: BLE001
        log("DXGI failed", type(e).__name__, e)
    json.dump({"desc": dx.desc if dx else None, "idle": dx.q() if dx else None, "mem": mem_status()}, open(os.path.join(O, "dxgi_idle.json"), "w"), indent=1)
    md = fut.result()
    R = D.Runner(W, O, b); R.main = {key: os.path.join(md, D.ARGV[key][0])}
    base = D.ARGV[key][1].replace("{M}", md.replace("\\", "/")).split()
    os.makedirs(os.path.join(O, "samp"), exist_ok=True)

    def run(name, argv, env=None):
        s = Sampler(dx, os.path.join(O, "samp", name + ".jsonl"))
        try:
            return R.launch(key, name, argv, env)
        finally:
            s.close()

    run("S1M", base)
    run("S1M_q8kv", base + ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"])
    run("bis_819200", D.setc(base, 819200))
    # ballast: a second server (bare Inkling, -c 131072, port+1) stays up during the launch
    benv = dict(os.environ); benv["PATH"] = os.pathsep.join([b, benv.get("PATH", "")])
    bl = open(os.path.join(O, "srv", "ballast.log"), "w", encoding="utf-8", errors="replace")
    bcmd = [os.path.join(b, I.SERVER), "-m", R.main[key], "--host", "127.0.0.1", "--port", str(I.PORT + 1)] + D.setc(D.bare(base), 131072)
    bp = subprocess.Popen(bcmd, stdout=bl, stderr=subprocess.STDOUT, env=benv)
    t0 = time.time(); up = False
    while time.time() - t0 < 600 and bp.poll() is None:
        if D.health(I.PORT + 1):
            up = True; break
        time.sleep(1)
    log("ballast up", up, "in %.0f s" % (time.time() - t0), json.dumps(dx.q() if dx else {}))
    if up:
        run("bis_819200_ballast", D.setc(base, 819200))
        run("bis_524288_ballast", D.setc(base, 524288))
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(bp.pid)], capture_output=True); bl.close(); time.sleep(5)
    run("bare", D.bare(base))
    run("bis_819200_rep", D.setc(base, 819200))
    D.win_diag(O)
    json.dump({"tag": I.TAG, "done": True}, open(os.path.join(O, "status.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
