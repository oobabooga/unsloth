"""Vulkan memory of the graphics chip without extra packages. chipmem.py read | take GIB_MAX (allocates until the driver refuses, then ends) | hold MIB_LEFT (holds the chip's memory until only that much is offered, stays until stopped)."""
import ctypes as C, json, os, sys, time
u32, u64, P = C.c_uint32, C.c_uint64, C.c_void_p; GIB, MIB = 1 << 30, 1 << 20
class App(C.Structure): _fields_ = [("s", u32), ("n", P), ("a", C.c_char_p), ("av", u32), ("e", C.c_char_p), ("ev", u32), ("api", u32)]
class Inst(C.Structure): _fields_ = [("s", u32), ("n", P), ("f", u32), ("app", P), ("lc", u32), ("l", P), ("ec", u32), ("e", P)]
class QI(C.Structure): _fields_ = [("s", u32), ("n", P), ("f", u32), ("fam", u32), ("c", u32), ("p", P)]
class DI(C.Structure): _fields_ = [("s", u32), ("n", P), ("f", u32), ("qc", u32), ("q", P), ("lc", u32), ("l", P), ("ec", u32), ("e", P), ("feat", P)]
class MT(C.Structure): _fields_ = [("flags", u32), ("heap", u32)]
class MH(C.Structure): _fields_ = [("size", u64), ("flags", u32), ("pad", u32)]
class MP(C.Structure): _fields_ = [("tc", u32), ("t", MT * 32), ("hc", u32), ("h", MH * 16)]
class MB(C.Structure): _fields_ = [("s", u32), ("n", P), ("budget", u64 * 16), ("usage", u64 * 16)]
class MP2(C.Structure): _fields_ = [("s", u32), ("n", P), ("m", MP)]
class AI(C.Structure): _fields_ = [("s", u32), ("n", P), ("size", u64), ("t", u32)]
def ok(r, what):
    if r: raise RuntimeError(f"{what}: {C.c_int32(r).value}")
V = C.CDLL(os.environ.get("CHIPMEM_DLL") or "vulkan-1.dll" if os.name == "nt" else "libvulkan.so.1"); inst, dev, n = P(), P(), u32(0)
app = App(0, None, b"chipmem", 1, b"none", 1, (1 << 22) | (2 << 12)); ok(V.vkCreateInstance(C.byref(Inst(1, None, 0, C.cast(C.byref(app), P), 0, None, 0, None)), None, C.byref(inst)), "instance")
V.vkEnumeratePhysicalDevices(inst, C.byref(n), None); G = (P * n.value)(); ok(V.vkEnumeratePhysicalDevices(inst, C.byref(n), G), "devices"); gpu = P(G[0])
def read():
    b = MB(1000237000); m = MP2(1000059006, C.cast(C.byref(b), P)); V.vkGetPhysicalDeviceMemoryProperties2(gpu, C.byref(m)); m = m.m
    return m, [{"heap": i, "size_mib": m.h[i].size // MIB, "device_local": m.h[i].flags & 1, "budget_mib": b.budget[i] // MIB, "used_mib": b.usage[i] // MIB} for i in range(m.hc)]
def say(**k): print(json.dumps({**k, "heaps": read()[1]}), flush = True)
def device():
    pr = C.c_float(1.0); q = QI(2, None, 0, 0, 1, C.cast(C.byref(pr), P)); ok(V.vkCreateDevice(gpu, C.byref(DI(3, None, 0, 1, C.cast(C.byref(q), P), 0, None, 0, None, None)), None, C.byref(dev)), "device")
def grab(heap, mib):
    """One block of a heap, written once so that it is really there."""
    m = read()[0]; T = [i for i in range(m.tc) if m.t[i].heap == heap and not m.t[i].flags & ~0xF]; T.sort(key = lambda i: (not m.t[i].flags & 2, i))
    for t in T:
        a = P(); r = V.vkAllocateMemory(dev, C.byref(AI(5, None, u64(mib * MIB), t)), None, C.byref(a))
        if r: continue
        if m.t[t].flags & 2:
            p = P()
            if not V.vkMapMemory(dev, a, u64(0), u64(mib * MIB), 0, C.byref(p)): C.memset(p, 1, mib * MIB)
        return a
def left(): return sum(max(0, h["budget_mib"] - h["used_mib"]) for h in read()[1])


mode = sys.argv[1]
if mode == "read": say(left_mib = left())
else:
    device(); say(event = "before", left_mib = left()); B = []; heaps = sorted(range(len(read()[1])), key = lambda i: -read()[1][i]["size_mib"]); stop = int(sys.argv[2]); t = time.time()
    for h in heaps:
        while True:
            if mode == "take" and len(B) * 512 >= stop * 1024 or mode == "hold" and left() - 512 < stop: break
            a = grab(h, 512)
            if not a: break
            B.append(a)
    say(event = "taken" if mode == "take" else "holding", mib = len(B) * 512, left_mib = left(), s = round(time.time() - t, 1))
    while mode == "hold": time.sleep(5); say(event = "still", left_mib = left())
