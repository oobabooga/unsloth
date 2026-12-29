#!/usr/bin/env python3
"""Probe: Windows commit charge per GiB of GPU memory, HIP and Vulkan (ctypes only, no model)."""
import argparse, ctypes as C, json, os, subprocess, sys, time
from pathlib import Path

GIB, MIB = 1 << 30, 1 << 20


class PERF(C.Structure):
    _fields_ = [("cb", C.c_uint32)] + [(n, C.c_size_t) for n in (
        "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable", "SystemCache",
        "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")] + [(n, C.c_uint32) for n in ("H", "P", "T")]


class PMC(C.Structure):
    _fields_ = [("cb", C.c_uint32), ("PageFaultCount", C.c_uint32)] + [(n, C.c_size_t) for n in (
        "PeakWS", "WS", "a", "b", "c", "d", "Pagefile", "PeakPagefile", "Private")]


def read():
    p, m = PERF(), PMC()
    p.cb, m.cb = C.sizeof(p), C.sizeof(m)
    C.windll.psapi.GetPerformanceInfo(C.byref(p), p.cb)
    C.windll.kernel32.GetCurrentProcess.restype = C.c_void_p
    C.windll.psapi.GetProcessMemoryInfo(C.c_void_p(C.windll.kernel32.GetCurrentProcess()), C.byref(m), m.cb)
    s = p.PageSize
    return dict(commit = p.CommitTotal * s // MIB, limit = p.CommitLimit * s // MIB, avail = p.PhysicalAvailable * s // MIB,
                ram = p.PhysicalTotal * s // MIB, private = m.Private // MIB)


def counters():
    q = ("$i=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage','\\GPU Adapter Memory(*)\\Shared Usage',"
         "'\\GPU Adapter Memory(*)\\Total Committed' -ErrorAction SilentlyContinue).CounterSamples;"
         "$i | Where-Object {$_.CookedValue -gt 50MB} | ForEach-Object { $_.Path + '=' + [int]($_.CookedValue/1MB) }")
    try:
        o = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output = True, text = True, timeout = 60)
        return [x.split("\\\\")[-1][-110:] for x in o.stdout.split("\n") if x.strip()]
    except Exception as e:  # noqa: BLE001
        return [repr(e)]


class Hip:
    def __init__(self):
        for n in ("amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"):
            try:
                self.l = C.WinDLL(n)
                break
            except OSError as e:
                err = e
        else:
            raise err
        self.name = n
        self.l.hipMalloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
        self.l.hipMemsetD8.argtypes = [C.c_void_p, C.c_ubyte, C.c_size_t]
        self.l.hipFree.argtypes = [C.c_void_p]
        assert self.l.hipInit(0) == 0
        f, t = C.c_size_t(), C.c_size_t()
        self.l.hipSetDevice(0)
        self.l.hipMemGetInfo(C.byref(f), C.byref(t))
        self.info = dict(dll = n, free = f.value // MIB, total = t.value // MIB)

    def alloc(self, n):
        p = C.c_void_p()
        r = self.l.hipMalloc(C.byref(p), n)
        if r == 0:
            r2 = self.l.hipMemsetD8(p, 7, n)
            self.l.hipDeviceSynchronize()
            return p, r2
        return None, r

    def free(self, p):
        self.l.hipFree(p)


class Vk:
    def __init__(self):
        v = self.v = C.WinDLL("vulkan-1.dll")
        P, U32, U64 = C.c_void_p, C.c_uint32, C.c_uint64

        class App(C.Structure):
            _fields_ = [("t", U32), ("n", P), ("a", C.c_char_p), ("av", U32), ("e", C.c_char_p), ("ev", U32), ("api", U32)]

        class Inst(C.Structure):
            _fields_ = [("t", U32), ("n", P), ("f", U32), ("app", C.POINTER(App)), ("lc", U32), ("l", P), ("ec", U32), ("e", P)]

        class Q(C.Structure):
            _fields_ = [("t", U32), ("n", P), ("f", U32), ("fam", U32), ("c", U32), ("p", C.POINTER(C.c_float))]

        class Dev(C.Structure):
            _fields_ = [("t", U32), ("n", P), ("f", U32), ("qc", U32), ("q", C.POINTER(Q)), ("lc", U32), ("l", P), ("ec", U32), ("e", P), ("ft", P)]

        class MT(C.Structure):
            _fields_ = [("flags", U32), ("heap", U32)]

        class MH(C.Structure):
            _fields_ = [("size", U64), ("flags", U32)]

        class MP(C.Structure):
            _fields_ = [("tc", U32), ("types", MT * 32), ("hc", U32), ("heaps", MH * 16)]

        class AI(C.Structure):
            _fields_ = [("t", U32), ("n", P), ("size", U64), ("idx", U32)]

        self.AI = AI
        app = App(0, None, b"probe", 1, b"probe", 1, (1 << 22) | (2 << 12))
        inst = P()
        r = v.vkCreateInstance(C.byref(Inst(1, None, 0, C.pointer(app), 0, None, 0, None)), None, C.byref(inst))
        assert r == 0, r
        n = U32()
        v.vkEnumeratePhysicalDevices(inst, C.byref(n), None)
        devs = (P * n.value)()
        v.vkEnumeratePhysicalDevices(inst, C.byref(n), devs)
        best = None
        for d in devs:
            raw = C.create_string_buffer(4096)
            v.vkGetPhysicalDeviceProperties(P(d), raw)
            name, kind = raw.raw[20:276].split(b"\0")[0].decode("utf-8", "replace"), int.from_bytes(raw.raw[16:20], "little")
            if kind in (1, 2) and (best is None or "AMD" in name or "Radeon" in name):
                best = (d, name, kind)
        d, name, kind = best
        mp = MP()
        v.vkGetPhysicalDeviceMemoryProperties(P(d), C.byref(mp))
        types = [(i, mp.types[i].flags, mp.types[i].heap) for i in range(mp.tc)]
        self.idx = next(i for i, f, h in types if f & 1 and not f & 2)
        prio = C.c_float(1.0)
        q = Q(2, None, 0, 0, 1, C.pointer(prio))
        self.dev = P()
        r = v.vkCreateDevice(P(d), C.byref(Dev(3, None, 0, 1, C.pointer(q), 0, None, 0, None, None)), None, C.byref(self.dev))
        assert r == 0, r
        self.info = dict(name = name, kind = {1: "integrated", 2: "discrete"}[kind], type = self.idx,
                         heaps = [(mp.heaps[i].size // MIB, mp.heaps[i].flags) for i in range(mp.hc)], heap = mp.types[self.idx].heap)

    def alloc(self, n):
        h = C.c_uint64()
        r = self.v.vkAllocateMemory(self.dev, C.byref(self.AI(5, None, n, self.idx)), None, C.byref(h))
        return (h if r == 0 else None), r

    def free(self, h):
        self.v.vkFreeMemory(self.dev, h, None)


def child(kind, steps, ballast):
    out = dict(kind = kind, before = read())
    api = (Hip if kind == "hip" else Vk)()
    out["info"] = api.info
    out["ready"], out["gpu0"] = read(), counters()
    held, rows = [], []
    for i in range(steps):
        p, r = api.alloc(GIB)
        time.sleep(0.5)
        rows.append(dict(gib = i + 1, rc = r, **read()))
        if p is None:
            break
        held.append(p)
    out["rows"], out["gpu1"] = rows, counters()
    for p in held:
        api.free(p)
    time.sleep(2)
    out["freed"] = read()
    if ballast:
        k = C.windll.kernel32
        k.VirtualAlloc.restype = C.c_void_p
        k.VirtualAlloc.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32, C.c_uint32]
        k.VirtualFree.argtypes = [C.c_void_p, C.c_size_t, C.c_uint32]
        s, b = read(), []
        want = s["limit"] - s["commit"] - 3072
        while want > 0:
            n = min(want, 4096)
            p = k.VirtualAlloc(None, n * MIB, 0x3000, 4)
            if not p:
                break
            b.append(p)
            want -= n
        short = read()
        p, r = api.alloc(5 * GIB)
        after = read()
        if p is not None:
            api.free(p)
        for x in b:
            k.VirtualFree(x, 0, 0x8000)
        out["ballast"] = dict(room = short["limit"] - short["commit"], rc = r, granted = p is not None, short = short, after = after)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state")
    ap.add_argument("--checkout", type = Path)
    ap.add_argument("--out", type = Path)
    ap.add_argument("--child")
    ap.add_argument("--steps", type = int, default = 6)
    a = ap.parse_args()
    if a.child:
        print("RESULT " + json.dumps(child(a.child, a.steps, True)))
        return 0
    obs = dict(state = a.state)
    for kind in ("hip", "vulkan"):
        try:
            r = subprocess.run([sys.executable, __file__, "--child", kind, "--steps", str(a.steps)], capture_output = True, text = True, timeout = 400)
            line = next((x for x in r.stdout.split("\n") if x.startswith("RESULT ")), None)
            obs[kind] = json.loads(line[7:]) if line else dict(error = (r.stdout + r.stderr)[-1500:], rc = r.returncode)
        except Exception as e:  # noqa: BLE001
            obs[kind] = dict(error = repr(e))
    a.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
    print(json.dumps(obs), file = sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
