"""Locks system RAM until only --avail GB stay available (a PC with less RAM), writes --ready, then holds until killed."""
import argparse, ctypes, json, time
import psutil

ap = argparse.ArgumentParser(); ap.add_argument("--avail", type = float, required = True); ap.add_argument("--ready", required = True); a = ap.parse_args()
k = ctypes.WinDLL("kernel32", use_last_error = True)
S = ctypes.c_size_t
k.GetCurrentProcess.restype = ctypes.c_void_p
k.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, S, S]
k.VirtualAlloc.restype = ctypes.c_void_p; k.VirtualAlloc.argtypes = [ctypes.c_void_p, S, ctypes.c_ulong, ctypes.c_ulong]
k.VirtualLock.argtypes = [ctypes.c_void_p, S]
CH, held, locked, errs = 1 << 30, [], 0, []
while psutil.virtual_memory().available > a.avail * 1e9 + CH and len(held) < 200:
    n = len(held) + 1
    if not k.SetProcessWorkingSetSize(k.GetCurrentProcess(), n * CH + (64 << 20), n * CH + (512 << 20)):
        errs.append(("ws", ctypes.get_last_error()))
    p = k.VirtualAlloc(None, CH, 0x3000, 4)
    if not p:
        errs.append(("alloc", ctypes.get_last_error())); break
    ctypes.memset(p, n % 251 + 1, CH); held.append(p)
    if k.VirtualLock(p, CH):
        locked += 1
    else:
        errs.append(("lock", ctypes.get_last_error()))
vm, sw = psutil.virtual_memory(), psutil.swap_memory()
open(a.ready, "w").write(json.dumps(dict(chunks = len(held), locked = locked, errs = errs[:5], avail_gb = round(vm.available / 1e9, 1), total_gb = round(vm.total / 1e9, 1), pagefile_total_gb = round(sw.total / 1e9, 1), pagefile_used_gb = round(sw.used / 1e9, 1))))
while True:
    time.sleep(5)
