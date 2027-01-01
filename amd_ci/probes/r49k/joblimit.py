"""A Windows job object: the commit memory of a process and all its children is limited, GPU memory included, like RAM plus a page file that cannot grow."""
import ctypes, subprocess
from ctypes import wintypes as w
class BASIC(ctypes.Structure): _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("flags", w.DWORD), ("c", ctypes.c_size_t), ("d", ctypes.c_size_t), ("e", w.DWORD), ("f", ctypes.c_size_t), ("g", w.DWORD), ("h", w.DWORD)]
class EXT(ctypes.Structure): _fields_ = [("basic", BASIC), ("io", ctypes.c_uint64 * 6), ("process_limit", ctypes.c_size_t), ("job_limit", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]


class Job:
    def __init__(self, mib):
        k = self.k = ctypes.WinDLL("kernel32", use_last_error = True); k.CreateJobObjectW.restype = w.HANDLE; k.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]; k.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]; k.QueryInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.c_void_p]; k.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.h = k.CreateJobObjectW(None, None); x = EXT(); x.basic.flags = 0x200; x.job_limit = mib << 20
        if not k.SetInformationJobObject(self.h, 9, ctypes.byref(x), ctypes.sizeof(x)): raise ctypes.WinError(ctypes.get_last_error())
    def popen(self, cmd, **kw):
        p = subprocess.Popen(cmd, creationflags = 0x4, **kw)  # suspended until it is in the job
        if not self.k.AssignProcessToJobObject(self.h, int(p._handle)): p.kill(); raise ctypes.WinError(ctypes.get_last_error())
        n = ctypes.WinDLL("ntdll"); n.NtResumeProcess.argtypes = [w.HANDLE]; n.NtResumeProcess(int(p._handle)); return p
    def peak_mib(self):
        x = EXT(); self.k.QueryInformationJobObject(self.h, 9, ctypes.byref(x), ctypes.sizeof(x), None); return x.peak_job >> 20
