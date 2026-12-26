"""Weights go GPU -> RAM -> GPU inside a cgroup that may hold only part of them; the rest of the machine keeps its RAM. Prints one JSON line."""
import json, os, sys, threading, time
import torch
S = float(os.environ.get("R27F_SCALE", "1")); DEV = os.environ.get("R27F_DEV", "cuda"); GB = 1 << 30; r = {"rounds": [], "setting": os.environ.get("GPU_PINNED_MIN_XFER_SIZE")}
cg = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().strip().split("::")[-1].split("\n")[0]
rd = lambda n: open(f"{cg}/{n}").read().strip(); cur = lambda: int(rd("memory.current")); swp = lambda: int(rd("memory.swap.current"))
def weight(i, size): return torch.randint(0, 256, (size,), dtype = torch.uint8, device = DEV, generator = torch.Generator(DEV).manual_seed(i))
sizes = [max(4096, int(((37 << 20) + 512 * (i % 7)) * S)) for i in range(160)] + [max(4096, int((4096 << (i % 9)) * S)) for i in range(600)]
LIM = [0]; model = [weight(i, n) for i, n in enumerate(sizes)]; ballast = torch.ones(int(1.0 * GB * S), dtype = torch.uint8); r["model_gb"] = round(sum(sizes) / 1e9, 2); r["cgroup_with_model_gb"] = round(cur() / 1e9, 2)
def use():
    while True:
        for k in range(0, ballast.numel(), 1 << 26): ballast[k : k + (1 << 26) : 4096] += 1; time.sleep(0.1)
T = time.time(); say = lambda m: print(f"STEP {time.time() - T:.1f} s {m} cgroup {cur() / 1e9:.2f} swap {swp() / 1e9:.2f} GB", flush = True)
V = os.environ.get("R27F_V", "touch"); r["variant"] = V
def trip():
    say("trip")
    for i, t in enumerate(model): model[i] = t.to("cpu", copy = True)
    del t; q = {"swap_from_the_limit_gb": round(swp() / 1e9, 2)}
    if (LIM[0] or V == "after") and swp() < 2 * GB * S:   # GPU memory may count for the cgroup: then the limit alone does not press
        try: open(f"{cg}/memory.reclaim", "w").write(str(int(3.5 * GB * S)))
        except OSError as x: q["reclaim"] = str(x)
    q["swap_after_out_gb"] = round(swp() / 1e9, 2); r["rounds"].append(q); say("out"); time.sleep(1)
    for i, t in enumerate(model): model[i] = t.to(DEV, copy = True)
    del t; bad = []; say("back")
    for i, t in enumerate(model):
        g = weight(i, t.numel()); d = (t != g).nonzero().view(-1)
        if d.numel(): bad.append([i, t.numel(), int(d.numel()), int(d[0]), int(d[-1])]); model[i] = g
    r["rounds"][-1].update(wrong = len(bad), list = bad[:12], seconds = round(time.time() - T, 1))
trip()
if V != "after":
    lim = int(cur() + (3.5 if V == "wide" else 1.5) * GB * S); open(f"{cg}/memory.max", "w").write(str(lim)); LIM[0] = lim; r["limit_gb"] = round(lim / 1e9, 2); V == "quiet" or threading.Thread(target = use, daemon = True).start(); time.sleep(1)
for _ in range(2): trip()
r["swap_events"] = rd("memory.events").replace("\n", " "); print("ONE " + json.dumps(r), flush = True); os._exit(0)
