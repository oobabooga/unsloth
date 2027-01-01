"""hold.py MIB: holds that much graphics memory until it is ended; never leaves less than 10 GB of RAM."""
import sys, torch
from pathlib import Path
left, kept = int(sys.argv[1]), []; torch.zeros(1, device = "cuda")
while left > 0:
    if int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) < 10e6: break
    n = min(left, 1024); kept.append(torch.zeros(n * 2**20, dtype = torch.uint8, device = "cuda")); left -= n
torch.cuda.synchronize(); print(f"held {sum(k.numel() for k in kept) >> 20} MiB, {left} left", flush = True); sys.stdin.read()
