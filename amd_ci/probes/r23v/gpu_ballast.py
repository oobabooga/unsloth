"""Takes memory of the integrated GPU's pool until only --left MiB of it are free, like on a PC with less RAM. The pool is RAM, so the RAM shrinks with it, for real. Exits with its parent.
Lets go of everything when less than --floor MiB of RAM are available: nobody else on the machine is hurt, and the arm counts as failed."""
import argparse, ctypes, json, os, signal, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--left", type = int, required = True); p.add_argument("--floor", type = int, default = 900); p.add_argument("--state", required = True); a = p.parse_args()
ctypes.CDLL(None).prctl(1, signal.SIGKILL)
try: open("/proc/self/oom_score_adj", "w").write("1000")
except Exception: pass
import torch
S = next(iter(Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total"))).parent
gtt = lambda q: int((S / f"mem_info_gtt_{q}").read_text()) >> 20
ram = lambda: {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.split()[1].isdigit()}
def note(**k):
    with open(a.state, "a") as f: f.write(json.dumps({"t": round(time.time(), 2), **k}) + "\n")
m = ram(); torch.zeros(1, device = "cuda")
if gtt("used") > 24000 or m["MemTotal"] - m["MemAvailable"] > 30000: note(event = "refused", why = f"gtt used {gtt('used')}, RAM used {m['MemTotal'] - m['MemAvailable']} MiB: somebody else works here"); sys.exit(3)
B = []
while (room := gtt("total") - gtt("used") - a.left) >= 64:
    n = min(1024, max(64, room)); B.append(torch.full((n << 20,), 7, dtype = torch.uint8, device = "cuda"))
torch.cuda.synchronize(); m = ram(); note(event = "holding", mib = sum(b.numel() for b in B) >> 20, left = gtt("total") - gtt("used"), gtt_total = gtt("total"), available = m["MemAvailable"], swap_free = m["SwapFree"], swap_total = m["SwapTotal"]); print("READY", flush = True)
while True:
    v = ram()["MemAvailable"]
    if v < a.floor: note(event = "released", available = v); os._exit(4)
    time.sleep(0.05)
