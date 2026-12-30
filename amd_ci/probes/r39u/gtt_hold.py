"""Uses GPU memory for real until only --leave MiB of the GPU's shared pool are left, so that every program (the engine too) reads the pool of a smaller PC."""
import argparse, ctypes, signal, time, torch
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--leave", type = int, required = True); a = p.parse_args(); ctypes.CDLL(None).prctl(1, signal.SIGKILL)
d = next(Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total")).parent; mib = lambda n: int((d / n).read_text()) >> 20
left = lambda: mib("mem_info_gtt_total") - mib("mem_info_gtt_used") + mib("mem_info_vram_total") - mib("mem_info_vram_used")
k = []
while left() - a.leave > 1024: k.append(torch.zeros(1 << 30, dtype = torch.uint8, device = "cuda")); torch.cuda.synchronize()
n = left() - a.leave
if n > 64: k.append(torch.zeros(n << 20, dtype = torch.uint8, device = "cuda")); int(k[-1][-1])
print("READY held", sum(x.numel() for x in k) >> 20, "left", left(), flush = True)
while True: time.sleep(5)
