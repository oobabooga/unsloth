"""Windows: graphics memory of one process and the system's commit, without a helper process."""
import ctypes
from ctypes import wintypes
NOCAP, MORE, NODATA = 0x00000200 | 0x00008000, 0x800007D2, 0x800007D5


class Value(ctypes.Structure): _fields_ = [("CStatus", wintypes.DWORD), ("doubleValue", ctypes.c_double)]
class Item(ctypes.Structure): _fields_ = [("szName", wintypes.LPWSTR), ("FmtValue", Value)]
class Mem(ctypes.Structure): _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD)] + [(n, ctypes.c_ulonglong) for n in ("TotalPhys", "AvailPhys", "TotalPageFile", "AvailPageFile", "TotalVirtual", "AvailVirtual", "AvailExtendedVirtual")]


class Gpu:
    NAMES = ("Dedicated Usage", "Shared Usage", "Total Committed")
    def __init__(self, instance):
        self.p = p = ctypes.WinDLL("pdh"); H = ctypes.POINTER(wintypes.HANDLE)
        p.PdhOpenQueryW.argtypes = [wintypes.LPCWSTR, ctypes.c_size_t, H]; p.PdhAddEnglishCounterW.argtypes = [wintypes.HANDLE, wintypes.LPCWSTR, ctypes.c_size_t, H]; p.PdhCollectQueryData.argtypes = [wintypes.HANDLE]
        p.PdhGetFormattedCounterArrayW.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        for n in ("PdhOpenQueryW", "PdhAddEnglishCounterW", "PdhCollectQueryData", "PdhGetFormattedCounterArrayW"): getattr(p, n).restype = wintypes.DWORD
        self.q = wintypes.HANDLE(); self.c = {}
        if p.PdhOpenQueryW(None, 0, ctypes.byref(self.q)): raise OSError("PdhOpenQueryW")
        for n in self.NAMES:
            h = wintypes.HANDLE(); s = p.PdhAddEnglishCounterW(self.q, f"\\GPU Process Memory({instance})\\{n}", 0, ctypes.byref(h))
            if s: raise OSError(f"counter {n}: {s:#x}")
            self.c[n] = h
    def read(self):
        """{name: (bytes, instances)} of one collection."""
        s = self.p.PdhCollectQueryData(self.q)
        if s: return {n: (0, 0) for n in self.NAMES} if s == NODATA else (_ for _ in ()).throw(OSError(f"collect {s:#x}"))
        return {n: self._sum(h) for n, h in self.c.items()}
    def _sum(self, h):
        size, count = wintypes.DWORD(0), wintypes.DWORD(0); s = self.p.PdhGetFormattedCounterArrayW(h, NOCAP, ctypes.byref(size), ctypes.byref(count), None)
        if s != MORE: return (0, 0)
        b = ctypes.create_string_buffer(size.value); s = self.p.PdhGetFormattedCounterArrayW(h, NOCAP, ctypes.byref(size), ctypes.byref(count), b)
        if s: return (0, 0)
        i = ctypes.cast(b, ctypes.POINTER(Item)); v = [i[k].FmtValue.doubleValue for k in range(count.value) if i[k].FmtValue.CStatus in (0, 1)]
        return (sum(v), len(v))


def system():
    m = Mem(); m.dwLength = ctypes.sizeof(Mem); ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(m)); return {"commit_free": m.AvailPageFile, "commit_limit": m.TotalPageFile, "ram_free": m.AvailPhys}
