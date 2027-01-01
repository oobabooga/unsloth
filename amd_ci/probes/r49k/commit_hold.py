"""Another program that holds commit memory (RAM + page file) without touching it, so that --free MiB stay free. Prints READY."""
import argparse, ctypes, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import winmem
p = argparse.ArgumentParser(); p.add_argument("--free", type = int, required = True); a = p.parse_args()
m = winmem.mem(); want = m[3] - m[2] - a.free; held = 0
if winmem.WIN:
    k = ctypes.windll.kernel32; k.VirtualAlloc.restype = ctypes.c_void_p; k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_ulong, ctypes.c_ulong]
    while held + 256 <= want and k.VirtualAlloc(None, 256 << 20, 0x3000, 0x04): held += 256
m = winmem.mem(); print("READY", held, "MiB held,", m[3] - m[2], "MiB of commit free, limit", m[3], "RAM free", m[0], flush = True)
winmem.die_with_parent()
while True: time.sleep(5)
