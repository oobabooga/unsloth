"""Holds RAM until only --free MiB are available, and commit until only --commit MiB are left, like on a smaller PC. Lets go of everything below --floor MiB."""
import argparse, ctypes, json, os, sys, time
import numpy as np
from winmem import MIB, WIN, die_with_parent, mem
p = argparse.ArgumentParser(); p.add_argument("--free", type = int, required = True); p.add_argument("--commit", type = int, required = True); p.add_argument("--floor", type = int, default = 600); p.add_argument("--state", required = True); a = p.parse_args(); die_with_parent(); CH = 256


def note(**k):
    with open(a.state, "a") as f: f.write(json.dumps({**k, "t": round(time.time(), 2)}) + "\n")
def say(e, **k): m = mem(); note(event = e, available = m[0], total = m[1], commit = m[2], commit_limit = m[3], **k)


blocks, addr, locked, err = [], [], True, 0
if WIN:
    K = ctypes.WinDLL("kernel32", use_last_error = True); K.VirtualAlloc.restype = ctypes.c_void_p; K.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    K.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; K.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong]; K.GetCurrentProcess.restype = ctypes.c_void_p; K.SetProcessWorkingSetSizeEx.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_ulong]
if mem()[0] < 40000 and not os.environ.get("BALLAST_ANYWHERE"): say("refused"); sys.exit(3)
say("before"); rnd = np.random.default_rng(1).integers(0, 1 << 62, CH * MIB // 8, dtype = np.int64); n = 0
while mem()[0] - a.free >= CH and not os.environ.get("BALLAST_ANYWHERE"):
    q = K.VirtualAlloc(None, CH * MIB, 0x3000, 4)
    if not q: err = ctypes.get_last_error(); break
    v = np.ctypeslib.as_array(ctypes.cast(q, ctypes.POINTER(ctypes.c_int64)), (CH * MIB // 8,)); v[:] = rnd; v[::512] += n; n += 1
    if locked:
        want = (n + 2) * CH * MIB
        if not K.SetProcessWorkingSetSizeEx(K.GetCurrentProcess(), want, want + 1024 * MIB, 0) or not K.VirtualLock(q, CH * MIB): locked = False; err = ctypes.get_last_error()
    blocks.append(v); addr.append(q)
spare = 0
while WIN and mem()[3] - mem()[2] - a.commit >= 1024:
    q = K.VirtualAlloc(None, 1024 * MIB, 0x3000, 4)
    if not q: break
    addr.append(q); spare += 1024
say("holding", mib = len(blocks) * CH, only_commit_mib = spare, locked = locked, error = err); print("READY", flush = True); i = low = 0
while True:
    if blocks and not locked: [blocks[(i + k) % len(blocks)][::512].sum() for k in range(max(1, len(blocks) // 60))]; i += max(1, len(blocks) // 60)
    m = mem()
    low = low + 1 if m[0] < a.floor else 0  # mapped model files count as used until Windows drops them: a short dip is no shortage
    if low > (0 if a.floor >= 600 else 40) or m[3] - m[2] < 300:
        say("released"); [K.VirtualFree(q, 0, 0x8000) for q in addr]; sys.exit(4)
    time.sleep(0.05)
