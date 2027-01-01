"""What the address space of another process is charged for (Windows): VirtualQueryEx, no extra packages."""
import ctypes, os
WIN = os.name == "nt"
class MBI(ctypes.Structure): _fields_ = [("base", ctypes.c_size_t), ("abase", ctypes.c_size_t), ("aprot", ctypes.c_ulong), ("part", ctypes.c_ulong), ("size", ctypes.c_size_t), ("state", ctypes.c_ulong), ("prot", ctypes.c_ulong), ("type", ctypes.c_ulong)]


def scan(pid):
    """MiB by kind. copy = a private view of a file (counts against commit in full), file = a shared or read-only view (does not count)."""
    if not WIN: return {}
    k = ctypes.windll.kernel32; k.OpenProcess.restype = ctypes.c_void_p; k.VirtualQueryEx.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]; k.VirtualQueryEx.restype = ctypes.c_size_t; k.CloseHandle.argtypes = [ctypes.c_void_p]
    h = k.OpenProcess(0x0400, False, pid); out, n, big = {}, 0, []
    if not h: return {"error": ctypes.GetLastError()}
    m, at = MBI(), 0
    while k.VirtualQueryEx(h, at, ctypes.byref(m), ctypes.sizeof(m)):
        if m.state == 0x1000:
            kind = {0x20000: "private", 0x1000000: "image"}.get(m.type) or ("copy" if m.aprot & 0xFF in (0x08, 0x80) else "file" if m.aprot & 0xFF in (0x02, 0x20) else "shared_rw")
            out[kind] = out.get(kind, 0) + m.size
            if m.size >= 256 << 20: big.append([kind, m.size >> 20, hex(m.prot)])
        n += 1; nxt = m.base + m.size
        if nxt <= at: break
        at = nxt
    k.CloseHandle(h); return {**{a: b >> 20 for a, b in out.items()}, "regions": n, "big": sorted(big, key = lambda x: -x[1])[:12]}
