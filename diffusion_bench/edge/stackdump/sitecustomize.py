"""Put first on a diffusion_bench-launched Studio's PYTHONPATH tail (setup_studio._write_shim): registers faulthandler on
SIGUSR1, so edge/surfaces.dump_stacks can get every thread's stack into the server log on a Hang (py-spy cannot
attach to a sibling under ptrace_scope 1). Then runs the sitecustomize this one shadows, if any."""

import faulthandler
import os
import signal
import sys

if hasattr(signal, "SIGUSR1"):
    faulthandler.register(signal.SIGUSR1, all_threads = True)

_here = os.path.dirname(os.path.abspath(__file__))
for _p in sys.path:
    _cand = os.path.join(_p or ".", "sitecustomize.py")
    if os.path.abspath(_p or ".") != _here and os.path.isfile(_cand):
        with open(_cand) as _fh:
            exec(compile(_fh.read(), _cand, "exec"), {"__name__": "sitecustomize", "__file__": _cand})
        break

# ---- kitcheck: is this server what a user gets? One line each for the HIP file torch runs on and for Studio's patches.
# A wrong answer ends the server, so the cell fails instead of giving a number (DBENCH_KITCHECK=warn: only the line).
if os.environ.get("UNSLOTH_STUDIO_HOME") and not os.environ.get("DBENCH_KITCHECK_ON"):
    os.environ["DBENCH_KITCHECK_ON"] = "1"  # the server only, not its compile workers

    def _kitcheck():
        import json
        import time

        def say(what, ok, **more):
            print("KITCHECK " + json.dumps({"check": what, "ok": ok, **more}), flush = True)
            if ok is False and os.environ.get("DBENCH_KITCHECK") != "warn":
                print(f"KITCHECK VOID {what}", flush = True)
                os._exit(86)

        def hip_file():
            import ctypes
            k = ctypes.WinDLL("kernel32")
            k.GetModuleHandleW.restype, k.GetModuleHandleW.argtypes = ctypes.c_void_p, [ctypes.c_wchar_p]
            k.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
            h = k.GetModuleHandleW("amdhip64_7.dll")
            if not h:
                return None
            b = ctypes.create_unicode_buffer(1024)
            k.GetModuleFileNameW(h, b, 1024)
            return b.value

        todo = {"hip", "patches"}
        while todo:
            time.sleep(0.5)
            t = sys.modules.get("torch")
            try:
                ready = t is not None and hasattr(t, "cuda") and t.cuda.is_initialized()
            except Exception:  # noqa: BLE001 - torch is still being imported
                ready = False
            if "hip" in todo and ready:
                try:
                    f = hip_file() if sys.platform == "win32" else None
                    gib = round(t.cuda.mem_get_info()[1] / 2**30, 2)
                    ok = None
                    if sys.platform == "win32" and getattr(t.version, "hip", None):
                        n = os.path.normcase(f or "")
                        ok = n.startswith(os.path.normcase(sys.prefix)) and "_rocm_sdk_core" in n
                    todo.discard("hip")
                    say("hip", ok, file = f, total_gib = gib)
                except Exception as e:  # noqa: BLE001
                    todo.discard("hip")
                    say("hip", False, error = repr(e)[:300])
            m = sys.modules.get("core.inference.diffusion_patch_backend")
            h = getattr(m, "_HELPERS", None)  # only read: None = Studio has not asked yet, {} = it could not load them
            if "patches" in todo and h is not None:
                todo.discard("patches")
                say("patches", bool(h.get("patch")))

    import threading
    threading.Thread(target = _kitcheck, daemon = True, name = "kitcheck").start()
