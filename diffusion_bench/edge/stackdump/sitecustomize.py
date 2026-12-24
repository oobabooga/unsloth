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

# ---- probe 10: what the memory check reads in this server
_f = os.environ.get("DBENCH_P10")
if _f and len(sys.argv) >= 0 and os.environ.get("UNSLOTH_STUDIO_HOME") and not os.environ.get("DBENCH_P10_ON"):
    os.environ["DBENCH_P10_ON"] = "1"  # only the server, not its children
    if _f == "nomask":
        for _k in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"): os.environ.pop(_k, None)
    if _f == "nohfend": os.environ.pop("HF_ENDPOINT", None)
    import threading, time
    def _say(*a): print("P10", _f, time.strftime("%H:%M:%S"), *a, flush=True)
    def _go():
        G = 2**30; seen = set()
        try:
            _say("env", {k: v for k, v in sorted(os.environ.items()) if not any(b in k.upper() for b in ("TOKEN", "KEY", "PASS", "SECRET", "AUTH", "ACTIONS_", "GITHUB_", "CRED"))})
            M = V = H = None
            while True:
                M, V, H = (sys.modules.get(n) for n in ("core.inference.diffusion_memory", "core.inference.video", "utils.hardware"))
                if H is not None and hasattr(H, "trusted_mem_get_info") and V is not None and hasattr(V, "get_video_backend") and hasattr(M, "_cuda_memory_reading"): break
                time.sleep(0.05)
            def wrap(mod, name, show):
                f = getattr(mod, name)
                def g(*a, **k):
                    try: r = f(*a, **k)
                    except Exception as e: _say(name, "RAISED", repr(e)[:300]); raise
                    try:
                        s = name + " " + show(r, a)
                        if s not in seen: seen.add(s); _say(s)
                    except Exception as e: _say(name, "show", repr(e)[:200])
                    return r
                setattr(mod, name, g)
            plan = lambda p: str({k: (getattr(p, "estimates", None) or {}).get(k) for k in ("safe_device_budget_mib", "model_dense_mib", "base_overhead_mib")}) + " " + str(getattr(p, "device_memory", None))
            wrap(H, "trusted_mem_get_info", lambda r, a: str([round(x / G, 2) for x in r])); wrap(M, "_cuda_memory_reading", lambda r, a: str(r))
            for m in (V, M): wrap(m, "unified_memory_shortfall_message", lambda r, a: ("REFUSED " if r else "passes ") + plan(a[0]))
            wrap(V, "raise_on_unified_memory_shortfall", lambda r, a: "passed " + plan(a[0])); wrap(V, "_video_unified_auto_int8", lambda r, a: str(r)); wrap(V, "_video_hosted_read_dit_gb", lambda r, a: str(r))
            _say("wrapped"); t = None; end = time.time() + 600
            while time.time() < end:
                time.sleep(3); t = sys.modules.get("torch")
                if t is not None and hasattr(t, "cuda") and t.cuda.is_initialized(): break
            for _ in range(5):
                _say("raw", [round(x / G, 2) for x in t.cuda.mem_get_info()], "props", round(t.cuda.get_device_properties(0).total_memory / G, 2), "override", M._unified_oversize_override()); time.sleep(20)
            import psutil
            _say("dlls", sorted({m.path[-100:] for m in psutil.Process().memory_maps() if any(k in m.path.lower() for k in ("amdhip", "amd_comgr", "hiprtc", "amdocl"))}))
        except Exception as e: _say("error", repr(e)[:400])
        _say("end"); os._exit(0)
    threading.Thread(target=_go, daemon=True).start()
