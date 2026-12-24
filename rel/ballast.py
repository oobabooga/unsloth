#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ballast.py TARGET_FREE_MIB [DEVICE] (ssa1221): hold VRAM through the HIP runtime (ctypes, libamdhip64) until hipMemGetInfo
free <= TARGET_FREE_MIB, touch every block (hipMemset), print READY, then sleep until killed (SIGTERM / SIGINT frees it).
Every 30 s it logs hipMemGetInfo free and the sysfs vram / gtt use, so an eviction of the ballast shows up in its log."""
import ctypes, glob, os, signal, sys, time

target = int(sys.argv[1]) << 20
dev = int(sys.argv[2]) if len(sys.argv) > 2 else 0
hip = None
cands = [os.environ.get("BALLAST_HIPLIB", "")] + ["libamdhip64.so", "libamdhip64.so.7", "libamdhip64.so.6"] + \
    sorted(glob.glob("/opt/rocm*/lib/libamdhip64.so*"))
for c in cands:
    if not c:
        continue
    try:
        hip = ctypes.CDLL(c); print("hip lib", c, flush=True); break
    except OSError:
        pass
if hip is None:
    print("BALLAST FAIL: no libamdhip64", flush=True); sys.exit(2)
hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
hip.hipMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
hip.hipMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
fr, tot = ctypes.c_size_t(), ctypes.c_size_t()


def sysfs():
    v = g = 0
    for d in glob.glob("/sys/class/drm/card*/device"):
        try:
            v += int(open(d + "/mem_info_vram_used").read()) >> 20; g += int(open(d + "/mem_info_gtt_used").read()) >> 20
        except Exception:
            pass
    return v, g


rc = hip.hipSetDevice(dev)
hip.hipMemGetInfo(ctypes.byref(fr), ctypes.byref(tot))
print("start dev %d rc %d free %d MiB total %d MiB target %d MiB sysfs vram/gtt %s" % (dev, rc, fr.value >> 20, tot.value >> 20, target >> 20, sysfs()), flush=True)
held, ptrs = 0, []
while fr.value > target:
    gap = fr.value - target
    step = (256 << 20) if gap > (256 << 20) else (gap - (4 << 20) if gap > (8 << 20) else (2 << 20))
    p = ctypes.c_void_p()
    if hip.hipMalloc(ctypes.byref(p), step) != 0:
        hip.hipGetLastError(); print("hipMalloc failed at step %d MiB" % (step >> 20), flush=True); break
    hip.hipMemset(p, 0, step); hip.hipDeviceSynchronize(); ptrs.append(p); held += step
    hip.hipMemGetInfo(ctypes.byref(fr), ctypes.byref(tot))
    if step <= (2 << 20):
        break
print("READY held %d MiB, free now %d MiB of %d, sysfs vram/gtt %s" % (held >> 20, fr.value >> 20, tot.value >> 20, sysfs()), flush=True)
stop = []
signal.signal(signal.SIGTERM, lambda *a: stop.append(1))
signal.signal(signal.SIGINT, lambda *a: stop.append(1))
while not stop:
    for _ in range(30):
        if stop:
            break
        time.sleep(1)
    hip.hipMemGetInfo(ctypes.byref(fr), ctypes.byref(tot))
    print("%s hold %d MiB free %d MiB sysfs vram/gtt %s" % (time.strftime("%H:%M:%S"), held >> 20, fr.value >> 20, sysfs()), flush=True)
print("released", flush=True)
