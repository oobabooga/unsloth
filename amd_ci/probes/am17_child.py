#!/usr/bin/env python3
"""Child entry (AM17): record how this process was launched (env, priority, affinity, job object, power
throttling, parent), run am17_cell.py in-process, then record torch thread counts and GPU memory.
Usable as a script (direct launch) or via run(argv) (multiprocessing target). Observes only."""
from __future__ import annotations
import json, os, runpy, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
_SECRET = ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "_KEY", "CREDENTIAL")


def _win_info():
    d = {}
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error = True)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        h = k.GetCurrentProcess()
        k.GetPriorityClass.argtypes = [wintypes.HANDLE]
        d["priority_class"] = hex(k.GetPriorityClass(h))
        pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
        k.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        if k.GetProcessAffinityMask(h, ctypes.byref(pm), ctypes.byref(sm)):
            d["affinity"] = [hex(pm.value), hex(sm.value)]
        injob = wintypes.BOOL()
        k.IsProcessInJob.argtypes = [wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL)]
        if k.IsProcessInJob(h, None, ctypes.byref(injob)):
            d["in_job"] = bool(injob.value)

        class PT(ctypes.Structure):
            _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]
        k.GetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        pt = PT(1, 0, 0)
        if k.GetProcessInformation(h, 4, ctypes.byref(pt), ctypes.sizeof(pt)):  # ProcessPowerThrottling
            d["power_throttling"] = [pt.ControlMask, pt.StateMask]
        else:
            d["power_throttling_err"] = ctypes.get_last_error()
        mp_ = wintypes.ULONG(0)
        if k.GetProcessInformation(h, 0, ctypes.byref(mp_), ctypes.sizeof(mp_)):  # ProcessMemoryPriority
            d["memory_priority"] = mp_.value
        k.GetThreadPriority.argtypes = [wintypes.HANDLE]
        k.GetCurrentThread.restype = wintypes.HANDLE
        d["main_thread_priority"] = k.GetThreadPriority(k.GetCurrentThread())
        # Console attached? multiprocessing children share the parent's console; a detached worker has none.
        d["console_window"] = bool(ctypes.WinDLL("kernel32").GetConsoleWindow())
    except Exception as e:
        d["err"] = repr(e)[:200]
    return d


def _posix_info():
    d = {}
    try:
        d["affinity_n"] = len(os.sched_getaffinity(0))
        d["nice"] = os.nice(0)
        with open("/proc/self/cgroup", encoding = "utf-8") as f:
            d["cgroup"] = f.read()[:300]
    except Exception as e:
        d["err"] = repr(e)[:200]
    return d


def _parent_name():
    try:
        import psutil
        p = psutil.Process().parent()
        return [p.pid, p.name(), " ".join(p.cmdline())[:300]]
    except Exception as e:
        return repr(e)[:100]


def run(argv):
    """argv = [diag_path, cell_script, cell args...]."""
    diag_path, cell = argv[0], argv[1:]
    d = {"t_start": time.time(), "pid": os.getpid(), "ppid": os.getppid(), "parent": _parent_name(),
         "executable": sys.executable, "argv": sys.argv[:4], "cwd": os.getcwd(),
         "env": {k: ("<redacted>" if any(s in k.upper() for s in _SECRET) else v) for k, v in sorted(os.environ.items())},
         "modules_before": sorted(m for m in ("torch", "numpy", "transformers", "unsloth") if m in sys.modules),
         "os": _win_info() if os.name == "nt" else _posix_info()}
    try:
        import multiprocessing as mp
        pp = mp.parent_process()
        d["mp_parent"] = None if pp is None else pp.pid
        d["mp_name"] = mp.current_process().name
    except Exception as e:
        d["mp_err"] = repr(e)[:100]
    try:
        d["stdin"] = [type(sys.stdin).__name__, getattr(sys.stdin, "name", None)]
    except Exception:
        pass
    with open(diag_path, "w", encoding = "utf-8") as f:
        json.dump(d, f, indent = 1, default = str)
    sys.argv = cell
    try:
        runpy.run_path(cell[0], run_name = "__main__")
    finally:
        try:
            import torch
            d["torch_threads"] = [torch.get_num_threads(), torch.get_num_interop_threads()]
            d["mem_get_info_gib_end"] = [round(x / 2**30, 2) for x in torch.cuda.mem_get_info()]
        except Exception as e:
            d["end_err"] = repr(e)[:200]
        with open(diag_path, "w", encoding = "utf-8") as f:
            json.dump(d, f, indent = 1, default = str)


if __name__ == "__main__":
    run(sys.argv[1:])
