"""Does the ROCm SDK folder that Studio adds to the DLL search (HIP_PATH) change which HIP torch loads, and with it the card's total? No model. argv: checkout, work dir."""
import os, subprocess, sys, tempfile
from pathlib import Path
T, W = sys.argv[1], Path(sys.argv[2]); BK = os.path.join(T, "studio", "backend")
MODS = "\ndef mods():\n import psutil\n return sorted({m.path for m in psutil.Process().memory_maps() if any(k in m.path.lower() for k in ('amdhip','amd_comgr','hiprtc','amdocl','rocblas.dll'))})\n"
PRE = "import os\nh=os.add_dll_directory(os.path.join(os.environ['HIP_PATH'],'bin'))\n"
R = ("import sys,os,torch;G=2**30\n" + MODS +
     "def r(w):\n f,t=torch.cuda.mem_get_info();p=torch.cuda.get_device_properties(0);print('P8',os.environ['P8'],w,'free',round(f/G,2),'total',round(t/G,2),'props',round(p.total_memory/G,2),flush=True)\n")
BARE = R + "r('start');print('P8',os.environ['P8'],'dlls',mods(),flush=True)\n"
THREAD = R + "import threading;t=threading.Thread(target=r,args=('in a thread',));t.start();t.join();r('main after')\n"
SRV = '''import os, sys, threading, time, runpy
def mods():
    import psutil
    return sorted({m.path for m in psutil.Process().memory_maps() if any(k in m.path.lower() for k in ('amdhip','amd_comgr','hiprtc','amdocl','rocblas.dll'))})
def watch():
    G = 2**30; end = time.time() + 150; seen = None; time.sleep(35)
    while time.time() < end:
        time.sleep(3)
        try:
            import torch as t
            from utils import hardware as H0; H0.detect_hardware()
            f, tot = t.cuda.mem_get_info(); p = t.cuda.get_device_properties(0)
            from core.inference.diffusion_device import resolve_diffusion_device_target as D
            import core.inference.diffusion_memory as M
            from utils import hardware as H
            now = (round(tot / G, 2), round(p.total_memory / G, 2))
            print("P8", os.environ["P8"], "server free", round(f / G, 2), "total", now[0], "props", now[1], "hip env", {k: v for k, v in os.environ.items() if k.startswith(("PAL", "AMD_S", "HIP", "HSA", "GPU", "ROC", "CUDA"))}, "snapshot", M.snapshot_device_memory(D()), "counted", H.rocm_windows_apu_free_bytes(0), "dlls", mods(), flush=True)
            if seen == now: break
            seen = now
        except Exception as e: print("P8", os.environ["P8"], "server error", repr(e)[:300], flush=True); break
    print("P8", os.environ["P8"], "server end", flush=True); os._exit(0)
threading.Thread(target=watch, daemon=True).start()
rp = sys.argv[1]; sys.argv = [rp, "--api-only", "--host", "127.0.0.1", "--port", sys.argv[2]]; sys.path.insert(0, os.path.dirname(rp)); runpy.run_path(rp, run_name="__main__")
'''
w = W / "p8_server.py"; w.write_text(SRV, encoding="utf-8")
KIT = {"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}
VAR = [("bare", {}, BARE), ("sdk_dll_dir", {}, PRE + BARE), ("server", {}, None), ("server_no_hip_path", {"HIP_PATH": ""}, None), ("bare_again", {}, BARE)]
print("P8 inherited", {k: v for k, v in os.environ.items() if k.startswith(("PAL", "AMD_S", "HIP", "HSA", "GPU", "ROC", "CUDA"))}, flush=True)
for i, (name, env, code) in enumerate(VAR):
    e = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY", *KIT)}; e.update(env, P8=name, PYTHONUTF8="1")
    if code is None:
        home = W / f"p8home{i}"; home.mkdir(parents=True, exist_ok=True); e.update(UNSLOTH_STUDIO_HOME=str(home), PYTHONPATH=BK); cmd = [sys.executable, "-u", str(w), os.path.join(BK, "run.py"), str(18990 + i)]; cwd = str(home)
    else: cmd = [sys.executable, "-c", code]; cwd = None
    try: p = subprocess.run(cmd, env=e, cwd=cwd, capture_output=True, text=True, timeout=300, errors="replace"); out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired: out, err, rc = "", "timeout", 124
    print("\n".join(l for l in (out + "\n" + err).splitlines() if l.startswith("P8")) or f"P8 {name} NO OUTPUT", "rc", rc, flush=True)
    if rc: print("\n".join(l for l in err.splitlines()[-12:] if "assw" not in l.lower()), flush=True)
print("P8 DONE", flush=True)
