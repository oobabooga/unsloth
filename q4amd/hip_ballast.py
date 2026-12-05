#!/usr/bin/env python3
"""hip_ballast.py --dll PATH --leave-mib N [--out FILE]: hipMalloc device memory in 64 MiB chunks until about N MiB stay free,
print one JSON line with "status": "READY", then hold it until killed. Uses the runtime DLL the server uses (ctypes, no torch)."""
import argparse
import ctypes
import json
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--dll", required=True)
ap.add_argument("--leave-mib", type=int, required=True)
ns = ap.parse_args()
hip = ctypes.CDLL(ns.dll)
free_b, total_b = ctypes.c_size_t(), ctypes.c_size_t()


def meminfo():
    rc = hip.hipMemGetInfo(ctypes.byref(free_b), ctypes.byref(total_b))
    return rc, free_b.value >> 20, total_b.value >> 20


rc, free0, total = meminfo()
held = []
chunk = 64
while True:
    rc, free, _ = meminfo()
    if rc != 0 or free <= ns.leave_mib:
        break
    want = min(chunk, free - ns.leave_mib)
    if want <= 0:
        break
    p = ctypes.c_void_p()
    if hip.hipMalloc(ctypes.byref(p), ctypes.c_size_t(want << 20)) != 0:
        if chunk > 1:
            chunk //= 2
            continue
        break
    held.append(p)
rc, free1, _ = meminfo()
print(json.dumps({"status": "READY", "free_before_mib": free0, "free_after_mib": free1, "total_mib": total, "held_mib": free0 - free1,
                  "chunks": len(held), "rc": rc}), flush=True)
while True:
    time.sleep(3600)
