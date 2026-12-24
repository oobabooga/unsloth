"""What Studio's memory check reads inside the real server process while LTX-2.5 starts to load (stopped before the model is read). argv: checkout (unused), work dir."""
import os, subprocess, sys
from pathlib import Path
W = Path(sys.argv[2]); SHA = "4874b81e24739ab166bf7d278223774f6f331d9a"; T = W / "p9main"
subprocess.run(["git", "init", "-q", str(T)], check=True); subprocess.run(["git", "-C", str(T), "fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", SHA], check=True); subprocess.run(["git", "-C", str(T), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
BK = str(T / "studio" / "backend")
SRV = r'''import os, sys, threading, time, runpy
def say(*a): print("P9", os.environ["P9"], *a, flush=True)
def mods():
    import psutil
    return sorted({m.path[-90:] for m in psutil.Process().memory_maps() if any(k in m.path.lower() for k in ('amdhip','amd_comgr','hiprtc','amdocl'))})
def watch():
    try:
        G = 2**30; time.sleep(30); import torch
        say("torch initialised before the load", torch.cuda.is_initialized())
        import core.inference.video as V, core.inference.diffusion_memory as M; from utils import hardware as H
        seen = set()
        def wrap(mod, name, show):
            f = getattr(mod, name)
            def g(*a, **k):
                try: r = f(*a, **k)
                except Exception as e: say(name, "RAISED", repr(e)[:300]); raise
                s = name + " " + show(r, a)
                if s not in seen: seen.add(s); say(s)
                return r
            setattr(mod, name, g)
        plan = lambda p: str({k: (getattr(p, "estimates", None) or {}).get(k) for k in ("safe_device_budget_mib", "model_dense_mib", "base_overhead_mib")}) + " " + str(getattr(p, "device_memory", None))
        wrap(H, "trusted_mem_get_info", lambda r, a: str([round(x / G, 2) for x in r]))
        wrap(M, "_cuda_memory_reading", lambda r, a: str(r))
        for m in (V, M):
            wrap(m, "unified_memory_shortfall_message", lambda r, a: ("REFUSED " if r else "passes ") + plan(a[0]))
        wrap(V, "raise_on_unified_memory_shortfall", lambda r, a: "passed " + plan(a[0]))
        wrap(V, "_video_unified_auto_int8", lambda r, a: str(r))
        b = V.get_video_backend(); say("begin_load", str(b.begin_load("unsloth/LTX-2.5-FP8"))[:200]); end = time.time() + 100
        while time.time() < end: time.sleep(5)
        say("raw", [round(x / G, 2) for x in torch.cuda.mem_get_info()], "props", round(torch.cuda.get_device_properties(0).total_memory / G, 2), "counted", H.rocm_windows_apu_free_bytes(0), "override", M._unified_oversize_override(), "dlls", mods())
        say("env", {k: v for k, v in os.environ.items() if k.startswith(("PAL", "AMD_S", "HIP", "HSA", "GPU", "ROC", "CUDA", "UNSLOTH_DIFF", "UNSLOTH_VRAM", "PYTORCH"))})
    except Exception as e: say("error", repr(e)[:500])
    say("end"); os._exit(0)
if __name__ == "__main__":
    threading.Thread(target=watch, daemon=True).start()
    rp = sys.argv[1]; sys.argv = [rp, "--api-only", "--host", "127.0.0.1", "--port", sys.argv[2]]; sys.path.insert(0, os.path.dirname(rp)); runpy.run_path(rp, run_name="__main__")
'''
w = W / "p9_server.py"; w.write_text(SRV, encoding="utf-8")
for i, (name, env) in enumerate((("server", {}), ("server_no_hip_path", {"HIP_PATH": ""}))):
    home = W / f"p9home{i}"; home.mkdir(parents=True, exist_ok=True)
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}; e.update({"P9": name, "PYTHONUTF8": "1", "UNSLOTH_STUDIO_HOME": str(home), "PYTHONPATH": BK, "HF_HOME": str(W / "p9hf")}, **env)
    try: p = subprocess.run([sys.executable, "-u", str(w), os.path.join(BK, "run.py"), str(18990 + i)], env=e, cwd=str(home), capture_output=True, text=True, timeout=400, errors="replace"); out = p.stdout + "\n" + p.stderr
    except subprocess.TimeoutExpired as x: out = "P9 timeout"
    ls = [l for l in out.splitlines() if l.startswith("P9") or "transformer_quant: auto" in l or "refusing" in l]
    print("\n".join(ls) or f"P9 {name} NO OUTPUT " + "\n".join(l for l in out.splitlines()[-15:] if "assw" not in l.lower()), flush=True)
print("P9 DONE", flush=True)
