"""Waits (30 min at most) until this shared machine has room for the model: no other job holds the card's memory."""
import glob, sys, time
def used():
    return sum(int(open(p).read()) for c in glob.glob("/sys/class/drm/card*/device") for p in glob.glob(c + "/mem_info_vram_used") + glob.glob(c + "/mem_info_gtt_used")) / 2**30
def avail(): return int(next(l for l in open("/proc/meminfo") if l.startswith("MemAvailable")).split()[1]) / 2**20
for i in range(61):
    u, a = used(), avail(); print(f"card memory in use {u:.1f} GiB, RAM available {a:.1f} GiB", flush=True)
    if u < 20 and a > 80: sys.exit(0)
    time.sleep(30)
sys.exit("no room after 30 min")
