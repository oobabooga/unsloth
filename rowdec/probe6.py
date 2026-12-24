"""Why does HIP report 76.8 GiB in a bare process and about 101 GiB in the Studio server on the same Windows PC? One process per variant, no model."""
import json, os, subprocess, sys
R = ("import sys,os,json,torch;G=2**30\n"
     "def r(w):\n f,t=torch.cuda.mem_get_info();p=torch.cuda.get_device_properties(0);print('P6',os.environ['P6'],w,'free',round(f/G,2),'total',round(t/G,2),'props',round(p.total_memory/G,2),flush=True)\n")
READ = R + "r('start');x=torch.ones(8*G//4,device='cuda');x.add_(1);torch.cuda.synchronize();r('8 GiB held');del x;torch.cuda.empty_cache();r('given back')\n"
B = "import sys,os;sys.path.insert(0,os.path.join(sys.argv[1],'studio','backend'))\n"
STUDIO = B + "import core.inference\n" + READ + ("from utils import hardware as H;H.detect_hardware();from core.inference.diffusion_device import resolve_diffusion_device_target as T;import core.inference.diffusion_memory as M\n"
     "print('P6',os.environ['P6'],'snapshot',M.snapshot_device_memory(T()),flush=True);print('P6 env',{k:v for k,v in os.environ.items() if k.startswith(('PAL','AMD_S','HIP','HSA','GPU','ROC'))},flush=True)\n")
S, A = {"PAL_DISABLE_SDMA": "1"}, {"AMD_SERIALIZE_COPY": "3"}
VAR = [("bare", {}, READ), ("sdma_off", S, READ), ("serialize", A, READ), ("both", {**S, **A}, READ), ("studio_import_first", {}, STUDIO), ("bare_again", {}, READ)]
for name, env, code in VAR:
    e = {k: v for k, v in os.environ.items() if k not in ("PAL_DISABLE_SDMA", "AMD_SERIALIZE_COPY")}
    p = subprocess.run([sys.executable, "-c", code, sys.argv[1]], env={**e, **env, "P6": name, "PYTHONUTF8": "1"}, capture_output=True, text=True, timeout=240)
    print("\n".join(l for l in p.stdout.splitlines() if l.startswith("P6")) or f"P6 {name} NO OUTPUT", "rc", p.returncode, flush=True)
    if p.returncode: print(p.stderr[-1200:], flush=True)
print("P6 DONE", flush=True)
