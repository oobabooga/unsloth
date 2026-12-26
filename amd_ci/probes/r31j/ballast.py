"""Holds RAM so that this PC has only --free MiB available, like a smaller one. Exits when its parent does. It lets go of everything at once when less than
--floor MiB are left, so nobody else on the machine is hurt: the arm then counts as failed (it would have swapped or been killed)."""
import argparse, ctypes, json, mmap, os, signal, sys, time
p = argparse.ArgumentParser(); p.add_argument("--free", type = int, required = True); p.add_argument("--floor", type = int, default = 700); p.add_argument("--state", required = True); a = p.parse_args()
libc = ctypes.CDLL(None, use_errno = True); libc.prctl(1, signal.SIGKILL); MIB = 1 << 20; CH = 256
try: open("/proc/self/oom_score_adj", "w").write("1000")
except Exception: pass


def info():
    d = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.split()[1].isdigit()}
    return d["MemAvailable"], d["MemTotal"], d["SwapTotal"], d["SwapFree"]


def note(**k):
    k["t"] = round(time.time(), 2)
    with open(a.state, "a") as f: f.write(json.dumps(k) + "\n")


avail, total, st, sf = info(); used = total - avail
if (total < 40000 or used > 30000) and not os.environ.get("BALLAST_ANYWHERE"): note(event = "refused", why = f"total {total} used {used} MiB: too small or somebody else works here"); sys.exit(3)
blocks = []; locked = True
while True:
    avail = info()[0]
    if avail - a.free < CH: break
    m = mmap.mmap(-1, CH * MIB); page = os.urandom(4096)
    for o in range(0, CH * MIB, 4096): m[o:o + 8] = page[:8]; 
    if locked:
        buf = (ctypes.c_char * (CH * MIB)).from_buffer(m); locked = libc.mlock(ctypes.byref(buf), ctypes.c_size_t(CH * MIB)) == 0; del buf
    blocks.append(m)
for m in blocks:
    try: m.madvise(14)
    except Exception: pass
note(event = "holding", mib = len(blocks) * CH, locked = locked, available = info()[0], total = total, swap_total = st, swap_free = sf); print("READY", flush = True)
i = 0; low = None
while True:
    av, _, _, f = info(); low = min(low if low is not None else f, f)
    if blocks:  # an idle page is the first one the kernel swaps out: touch every page about every 6 s
        for _ in range(max(1, len(blocks) // 60)): m = blocks[i % len(blocks)]; i += 1; memoryview(m)[::4096].tobytes()
        if i % (len(blocks) * 5) < max(1, len(blocks) // 60): note(event = "touched", available = av, swap_free = f)
    if av < a.floor:
        blocks.clear(); import gc; gc.collect(); note(event = "released", available = av); sys.exit(4)
    time.sleep(0.03)
