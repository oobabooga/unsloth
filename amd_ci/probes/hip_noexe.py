"""Builds the kernel in a job object: how many processes did that start? Then a damaged cache file and a refused compiler."""
import ctypes, json, os, sys, time, glob
from ctypes import wintypes as w
k = ctypes.WinDLL("kernel32", use_last_error = True); k.CreateJobObjectW.restype = w.HANDLE; k.GetCurrentProcess.restype = w.HANDLE
class Info(ctypes.Structure): _fields_ = [("a", ctypes.c_int64), ("b", ctypes.c_int64), ("c", ctypes.c_int64), ("d", ctypes.c_int64), ("faults", w.DWORD), ("total", w.DWORD), ("active", w.DWORD), ("ended", w.DWORD)]
import torch; torch.zeros(1).cuda(); sys.path.insert(0, sys.argv[2]); os.environ["UNSLOTH_IS_PRESENT"] = "1"; os.environ["UNSLOTH_NF4_ROWS_CACHE_DIR"] = os.path.join(os.path.dirname(sys.argv[1]), "co2")
job = w.HANDLE(k.CreateJobObjectW(None, None)); R = {"assigned": bool(k.AssignProcessToJobObject(job, w.HANDLE(k.GetCurrentProcess())))}
def total(): i = Info(); assert k.QueryInformationJobObject(job, 1, ctypes.byref(i), ctypes.sizeof(i), None); return i.total
import importlib.util as u; s = u.spec_from_file_location("hip", os.path.join(sys.argv[2], "unsloth", "kernels", "nf4_rows_hip.py")); H = u.module_from_spec(s); s.loader.exec_module(H)
R["before"] = total(); t = time.time()
for c in ((1, 2, 8), (2, 2, 8), (4, 1, 8), (2, 4, 4)): H._kernel(0, True, c)
R["four_builds_s"] = time.time() - t; R["after"] = total(); R["compiler"] = H._compiler_version(); R["files"] = [os.path.getsize(f) for f in glob.glob(os.environ["UNSLOTH_NF4_ROWS_CACHE_DIR"] + "/*")]
import subprocess; subprocess.run(["cmd", "/c", "exit"]); R["control_after_one_exe"] = total(); json.dump(R, open(sys.argv[1], "w")); print(R)
