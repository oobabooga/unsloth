import subprocess, sys, os, time
here = os.path.dirname(os.path.abspath(__file__)); cold = os.path.join(here, "coldmem.py")
py = sys.executable
print(subprocess.run([py, "-c", "import torch,sys;print(torch.__version__,torch.version.hip,torch.cuda.get_device_name(0),sys.version)"], capture_output=True, text=True).stdout, flush=True)
print(subprocess.run([py, cold, "purge"], capture_output=True, text=True).stdout[-300:], flush=True)
M = [("each", "z"), ("256", "z"), ("each+busy", "z"), ("256+busy", "z"), ("1024", "z"), ("one", "z"), ("64", "z"), ("each", "q"), ("256", "q")]
for mode, model in M + M[::-1]:
    try: p = subprocess.run([py, os.path.join(here, "alloc.py"), mode, model], capture_output=True, text=True, timeout=120); print(p.stdout.strip() or p.stderr[-500:], flush=True)
    except subprocess.TimeoutExpired: print("TIMEOUT", mode, model, flush=True)
    time.sleep(2)
