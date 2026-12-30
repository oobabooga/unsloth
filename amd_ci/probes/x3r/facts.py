"""What this PC says about its GPU memory, and what page-locked RAM, GPU memory and giving it back do to the counters. One JSON line per fact."""
import json, subprocess, time, torch, sys
from winmem import Counters, mem
C = Counters(sys.argv[1]); G = 1 << 30
def say(n, **k):
    time.sleep(2.5); t = time.time(); f, tot = torch.cuda.mem_get_info(); m = mem(); r = (C.rows() or [(0, {})])[-1][1]
    print("FACT " + json.dumps({"n": n, "hip_free": f >> 20, "hip_total": tot >> 20, "ram_available": m[0], "ram_total": m[1], "commit": m[2], "commit_limit": m[3], "shared": int(r.get("Shared Usage", 0)) >> 20, "dedicated": int(r.get("Dedicated Usage", 0)) >> 20, **k}), flush = True)
p = torch.cuda.get_device_properties(0); say("start", props = p.total_memory >> 20, integrated = bool(getattr(p, "is_integrated", getattr(p, "integrated", 0))), name = p.name, torch = torch.__version__)
x = torch.ones(8 * G // 4, device = "cuda"); torch.cuda.synchronize(); say("8 GiB on the GPU"); del x; t = time.time(); torch.cuda.empty_cache(); a0 = mem()[0]; time.sleep(0.1); say("given back", s = round(time.time() - t, 2), available_after_0_1_s = mem()[0], available_at_once = a0)
h = torch.ones(8 * G // 4); say("8 GiB of ordinary RAM"); t = time.time(); y = h.to("cuda"); torch.cuda.synchronize(); s1 = time.time() - t; t = time.time(); y = y.cpu(); s2 = time.time() - t; torch.cuda.empty_cache(); say("copied to the GPU and back", to_gpu_s = round(s1, 2), back_s = round(s2, 2)); del y
try: q = h.pin_memory(); say("8 GiB page-locked beside it"); t = time.time(); y = q.to("cuda", non_blocking = True); torch.cuda.synchronize(); say("page-locked copied to the GPU", to_gpu_s = round(time.time() - t, 2)); del q, y
except Exception as e: say("page-locking failed", error = str(e)[:200])
del h; torch.cuda.empty_cache(); C.stop()
print(subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_PageFileUsage | Format-List Name,AllocatedBaseSize,CurrentUsage,PeakUsage; Get-CimInstance Win32_ComputerSystem | Format-List TotalPhysicalMemory,AutomaticManagedPagefile; Get-CimInstance Win32_VideoController | Format-List Name,AdapterRAM,DriverVersion; Get-ChildItem 'HKLM:\\SOFTWARE\\Microsoft\\DirectX' | ForEach-Object { Get-ItemProperty $_.PSPath } | Format-List Description,AdapterFamily,DedicatedVideoMemory,DedicatedSystemMemory,SharedSystemMemory"], capture_output = True, text = True).stdout)
