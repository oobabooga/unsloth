#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Probe: how much GPU memory does Windows give one process on an AMD integrated GPU, and which readings say so beforehand?
A llama-server (public Vulkan package) with a small public model and a very long context holds a chosen amount. Observes only."""
from __future__ import annotations
import argparse, ctypes, json, os, re, subprocess, sys, threading, time, traceback, urllib.request, zipfile
from pathlib import Path

TAG = "b13656-mix-4a00bd3"
PKG = f"https://github.com/unslothai/llama.cpp/releases/download/{TAG}/app-{TAG}-windows-x64-vulkan.zip"
MODEL = "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf"
MIB = 1 << 20
PS = ["powershell.exe", "-NoProfile", "-Command"]


def ps(cmd, t=40):
    try:
        return subprocess.run([*PS, cmd], capture_output=True, text=True, errors="replace", timeout=t).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return repr(e)


class GUID(ctypes.Structure):
    _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]


def guid(s):
    p = s.split("-")
    return GUID(int(p[0], 16), int(p[1], 16), int(p[2], 16), (ctypes.c_ubyte * 8)(*bytes.fromhex(p[3] + p[4])))


class DESC1(ctypes.Structure):
    _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint), ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint),
                ("DedicatedVideo", ctypes.c_size_t), ("DedicatedSystem", ctypes.c_size_t), ("SharedSystem", ctypes.c_size_t), ("Luid", ctypes.c_int64), ("Flags", ctypes.c_uint)]


class INFO(ctypes.Structure):
    _fields_ = [("Budget", ctypes.c_uint64), ("CurrentUsage", ctypes.c_uint64), ("AvailableForReservation", ctypes.c_uint64), ("CurrentReservation", ctypes.c_uint64)]


def dxgi():
    """what DXGI reports for each adapter: sizes, and this process' budget in the local and the non-local group (MiB)"""
    out = []
    try:
        d = ctypes.WinDLL("dxgi"); f = ctypes.c_void_p()
        d.CreateDXGIFactory1.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        hr = d.CreateDXGIFactory1(ctypes.byref(guid("770aae78-f26f-4dba-a829-253c83d1b387")), ctypes.byref(f))
        if hr:
            return "CreateDXGIFactory1 %#x" % (hr & 0xFFFFFFFF)

        def call(obj, idx, *args, types=()):
            v = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
            return ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *types)(v[idx])(obj, *args)
        for i in range(8):
            a = ctypes.c_void_p()
            if call(f, 12, i, ctypes.byref(a), types=(ctypes.c_uint, ctypes.c_void_p)):
                break
            s = DESC1(); call(a, 10, ctypes.byref(s), types=(ctypes.c_void_p,))
            r = dict(luid=s.Luid, name=s.Description, vendor=s.VendorId, dedicated_video=s.DedicatedVideo // MIB, dedicated_system=s.DedicatedSystem // MIB, shared_system=s.SharedSystem // MIB)
            b = ctypes.c_void_p()
            if not call(a, 0, ctypes.byref(guid("645967a4-1392-4310-a798-8053ce3e93fd")), ctypes.byref(b), types=(ctypes.c_void_p, ctypes.c_void_p)):
                for g, n in ((0, "local"), (1, "non_local")):
                    q = INFO(); hr = call(b, 14, 0, g, ctypes.byref(q), types=(ctypes.c_uint, ctypes.c_int, ctypes.c_void_p))
                    r[n] = {k: getattr(q, k) // MIB for k, _ in INFO._fields_} if not hr else "%#x" % (hr & 0xFFFFFFFF)
            out.append(r)
    except Exception as e:  # noqa: BLE001
        out.append(repr(e))
    return out


def segments():
    """commit limit, committed and resident MiB of each memory segment, as the Windows graphics kernel counts them (D3DKMTQueryStatistics, what Task Manager reads)"""
    out = []
    try:
        import struct
        g = ctypes.WinDLL("gdi32"); L = {}
        for a in DX_LUIDS():
            b = ctypes.create_string_buffer(1024); struct.pack_into("<Iq", b, 0, 0, a[1]); st = g.D3DKMTQueryStatistics(b)
            n, nodes = struct.unpack_from("<II", b, 24); L = dict(name=a[0], status="%#x" % (st & 0xFFFFFFFF), segments=n, nodes=nodes, rows=[])
            for i in range(min(n, 16)):
                b = ctypes.create_string_buffer(1024); struct.pack_into("<Iq", b, 0, 3, a[1])
                for at in (792, 800): struct.pack_into("<I", b, at, i)
                st = g.D3DKMTQueryStatistics(b); q = struct.unpack_from("<QQQ", b, 24)
                L["rows"].append(dict(id=i, status="%#x" % (st & 0xFFFFFFFF), commit_limit=q[0] // MIB, committed=q[1] // MIB, resident=q[2] // MIB, raw=[x for x in struct.unpack_from("<14Q", b, 48)]))
            out.append(L)
    except Exception as e:  # noqa: BLE001
        out.append(repr(e))
    return out


def DX_LUIDS():
    return [(r["name"], r["luid"]) for r in dxgi() if isinstance(r, dict)]


class MEM(ctypes.Structure):
    _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(k, ctypes.c_uint64) for k in ("total", "avail", "commit_limit", "commit_free", "vt", "va", "x")]


def ram():
    m = MEM(); m.n = ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return {k: getattr(m, k) // MIB for k in ("total", "avail", "commit_limit", "commit_free")}


def counters():
    t = ps("(Get-Counter '\\GPU Adapter Memory(*)\\*').CounterSamples | ForEach-Object { $_.Path + '=' + $_.CookedValue }")
    r = {}
    for k, v in re.findall(r"\\(dedicated usage|shared usage|total committed)=(\d+)", t):
        r[k] = r.get(k, 0) + int(v) // MIB
    return r


def get(url, f):
    for i in range(5):
        try:
            urllib.request.urlretrieve(url, str(f) + ".part"); os.replace(str(f) + ".part", f); return
        except OSError:
            time.sleep(10)
    raise SystemExit("download failed " + url)


def serve(exe, model, mib, port, tmp, extra=()):
    """one llama-server that wants about ``mib`` of GPU memory; stops it again. Highest counters while it runs."""
    ctx = int((mib - 900) * 1024 / 112) // 256 * 256; log = tmp / f"s{port}.log"
    a = [str(exe), "-m", str(model), "-c", str(ctx), "-ngl", "99", "--parallel", "1", "--fit", "off", "--port", str(port), "--host", "127.0.0.1", "--flash-attn", "on", *extra]
    r = dict(asked=mib, ctx=ctx, ram_before=ram()); t = time.time(); top = {}
    with open(log, "w", encoding="utf-8") as g:
        p = subprocess.Popen(a, stdout=g, stderr=subprocess.STDOUT)
    stop = threading.Event()

    def watch():
        while not stop.is_set():
            for k, v in {**counters(), "ram_used": r["ram_before"]["avail"] - ram()["avail"]}.items():
                top[k] = max(top.get(k, 0), v)
    th = threading.Thread(target=watch); th.start(); ok = False
    while time.time() - t < 240 and p.poll() is None:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3).status == 200:
                ok = True; break
        except OSError:
            time.sleep(0.5)
    r["load_s"] = round(time.time() - t, 1)
    if ok:
        try:
            q = urllib.request.Request(f"http://127.0.0.1:{port}/completion", json.dumps({"prompt": "The capital of France is", "n_predict": 64, "temperature": 0}).encode(), {"Content-Type": "application/json"})
            d = json.load(urllib.request.urlopen(q, timeout=120)); r["tok_s"] = round(d["timings"]["predicted_per_second"], 1); r["text"] = d["content"][:60]
        except Exception as e:  # noqa: BLE001
            r["ask_error"] = repr(e)
        time.sleep(2); r["dxgi_beside"] = dxgi(); r["segments_beside"] = segments(); r["ram_beside"] = ram()
    r["ready"], r["exit"] = ok, p.poll(); stop.set(); th.join(); r["top"] = top
    if p.poll() is None:
        p.kill()
    p.wait(); t = log.read_text(encoding="utf-8", errors="replace").splitlines()
    if not ok or r.get("ask_error"):
        r["log"] = [x[:260] for x in t if re.search(r"buffer size|error|fail|abort|assert|OutOf|exception|Vulkan0", x, re.I)][-16:] + ["..."] + [x[:260] for x in t[-6:]]
    time.sleep(4); return r


class Ballast:
    """another process that fills and keeps using RAM"""

    def __init__(s, gib):
        code = f"import time\nb=[bytearray(1<<30) for _ in range({gib})]\nfor x in b:\n  x[::4096]=b'1'*(1<<18)\nprint('ok',flush=True)\nwhile True:\n  for x in b: x[::4096]=b'2'*(1<<18)\n  time.sleep(1)"
        s.p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True); s.p.stdout.readline()

    def end(s):
        s.p.kill(); s.p.wait(); time.sleep(3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--minutes", type=float, default=35); ap.add_argument("--lo", type=int, default=84000); ap.add_argument("--hi", type=int, default=89000); ap.add_argument("--work", type=Path); ap.add_argument("--no-ballast", action="store_true"); A, _ = ap.parse_known_args()
    o = {"state": A.state}

    def save():
        A.out.write_text(json.dumps(o, indent=1), encoding="utf-8")
    if A.state != "head":
        o["_skipped"] = "measured once, at the head"; save(); return 0
    end = time.time() + A.minutes * 60; tmp = A.work or Path(os.environ.get("RUNNER_TEMP") or ".").resolve() / "shared_limit"; tmp.mkdir(parents=True, exist_ok=True)
    try:
        o["host"] = os.environ.get("RUNNER_NAME"); o["ram"], o["dxgi"], o["counters"] = ram(), dxgi(), counters()
        o["segments"] = segments(); save()
        o["pagefile"] = ps("Get-CimInstance Win32_PageFileUsage | Select-Object Name,AllocatedBaseSize,CurrentUsage | ConvertTo-Json -Compress")
        o["modules"] = ps("(Get-CimInstance Win32_PhysicalMemory | Measure-Object Capacity -Sum).Sum/1MB"); o["bios"] = ps("(Get-CimInstance Win32_BIOS).SMBIOSBIOSVersion")
        o["driver"] = ps("Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion,AdapterRAM | ConvertTo-Json -Compress")
        o["registry"] = ps("Get-ChildItem 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}' -EA SilentlyContinue | ForEach-Object { Get-ItemProperty $_.PSPath -EA SilentlyContinue } | Select-Object DriverDesc,'HardwareInformation.qwMemorySize',*Shared*,*Carve*,*VGM*,*UMA* | ConvertTo-Json -Compress; Get-ItemProperty 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\GraphicsDrivers' | ConvertTo-Json -Compress -Depth 1"); save()
        z, m = tmp / "v.zip", tmp / "m.gguf"
        if not (tmp / "bin").exists():
            get(PKG, z); zipfile.ZipFile(z).extractall(tmp / "bin")
        if not m.exists():
            get(MODEL, m)
        exe = next((tmp / "bin").rglob("llama-server.exe")); o["devices"] = subprocess.run([str(exe), "--list-devices"], capture_output=True, text=True, errors="replace", timeout=90).stdout[-600:]; save()
        port = [18600]; o["runs"] = []

        def run(what, mib, *extra):
            if time.time() > end:
                return None
            port[0] += 1; r = serve(exe, m, mib, port[0], tmp, extra); r["what"] = what; o["runs"].append(r); save(); print(what, mib, "ready" if r["ready"] else "FAILED", r["top"], flush=True); return r

        def search(what, lo, hi, step=400, *extra):
            """highest amount that runs; lo is expected to run, hi to fail"""
            a, b = run(what, lo, *extra), run(what, hi, *extra)
            if not a or not b or not a["ready"] or b["ready"]:
                o.setdefault("limits", {})[what] = "outside %d to %d" % (lo, hi); save(); return
            while hi - lo > step:
                mid = (lo + hi) // 2; r = run(what, mid, *extra)
                if r is None:
                    break
                lo, hi = (mid, hi) if r["ready"] else (lo, mid)
            o.setdefault("limits", {})[what] = [lo, hi]; save()
        [run("alone", x) for x in (A.lo, A.hi)]
        for gib in ():
            b = Ballast(gib)
            try:
                o.setdefault("ballast", {})[gib] = {"ram": ram(), "dxgi": dxgi()}; free = ram()["avail"]
                search("ballast %d GiB" % gib, 40000, 89000 if free > 89000 else free + 4000, 1000)
            finally:
                b.end()
        o["done"] = True
    except BaseException:  # noqa: BLE001
        o["error"] = traceback.format_exc()[-1500:]
    save(); return 0


if __name__ == "__main__":
    raise SystemExit(main())
