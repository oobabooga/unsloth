"""Studio's run.py as a user starts it, with a thread that notes when amdhip64 appears in the process, from which file, and what every thread was doing then. Imports nothing of Studio or torch itself."""
import ctypes, os, runpy, sys, threading, time, traceback
def say(*a): print("P11", os.environ["P11"], round(time.time() - T0, 1), *a, flush=True)
T0 = time.time()
def path(name):
    k = ctypes.WinDLL("kernel32"); k.GetModuleHandleW.restype = ctypes.c_void_p; k.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]; k.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
    h = k.GetModuleHandleW(name)
    if not h: return None
    b = ctypes.create_unicode_buffer(600); k.GetModuleFileNameW(h, b, 600); return b.value
def watch():
    first = {}
    while time.time() - T0 < 600:
        time.sleep(0.01)
        for m in ("torch", "triton", "diffusers"):
            if m in sys.modules and m not in first: first[m] = 1; say("import started:", m)
        p = path("amdhip64_7.dll")
        if p and "hip" not in first:
            first["hip"] = p; say("HIP LOADED", p)
            names = {t.ident: t.name for t in threading.enumerate()}
            for i, f in sys._current_frames().items():
                if i == threading.get_ident(): continue
                s = [f"{os.path.basename(os.path.dirname(x.filename))}/{os.path.basename(x.filename)}:{x.name}:{x.lineno}" for x in traceback.extract_stack(f) if "importlib" not in x.filename and "frozen" not in x.filename]
                if len(s) > 3: say("  thread", names.get(i), " < ".join(reversed(s[-26:])))
        t = sys.modules.get("torch")
        if p and t is not None and hasattr(t, "cuda") and "total" not in first:
            try:
                if t.cuda.is_initialized(): first["total"] = 1; say("TOTAL", round(t.cuda.mem_get_info()[1] / 2**30, 2), "props", round(t.cuda.get_device_properties(0).total_memory / 2**30, 2), "file", path("amdhip64_7.dll"), "comgr", path("amd_comgr.dll") or path("amd_comgr_3.dll"))
            except Exception as e: say("total", repr(e)[:200])
        if "total" in first: return
if __name__ == "__main__":
    threading.Thread(target=watch, daemon=True).start()
    rp = sys.argv[1]; sys.argv = [rp, "--api-only", "--host", "127.0.0.1", "--port", sys.argv[2]]; sys.path.insert(0, os.path.dirname(rp)); runpy.run_path(rp, run_name="__main__")
