"""Does PyTorch's processor allocator on Windows give memory back that one thread filled and another one freed? One line of JSON."""
import ctypes, gc, json, os, sys, threading, time
import psutil, torch
import regions
P = psutil.Process(); priv = lambda: getattr(P.memory_info(), "private", P.memory_info().rss) >> 20; r = {"torch": torch.__version__, "env": {k: v for k, v in os.environ.items() if k.startswith("MIMALLOC")}, "start": priv()}; keep = []
def fill(n = 560):
    for i in range(n): keep.append(torch.full((2048, 2048 + 8 * (i % 7)), 1.0).to(torch.bfloat16))  # 16 MiB in, 8 MiB kept, as a converting load does
def timed(f): t = time.perf_counter(); f(); return round(time.perf_counter() - t, 2)
def run(f): t = threading.Thread(target = f); t.start(); t.join()
r["fill_s"] = timed(lambda: run(fill)); r["full"] = priv(); keep.clear(); gc.collect(); r["freed"] = priv(); time.sleep(3); r["after_3s"] = priv()
run(lambda: [torch.ones(1 << 20) for _ in range(50)]); r["after_small_use"] = priv()
r["nudges"] = []
for mib, every, n in ((8, 0.15, 12), (40, 0.15, 12), (64, 0.0, 12), (64, 0.15, 12), (256, 0.15, 12), (1536, 0.15, 12)):
    if priv() < r["full"] - 1500: run(fill); keep.clear(); gc.collect()
    was, t, seen = priv(), time.perf_counter(), []
    for _ in range(n): torch.empty(mib << 20, dtype = torch.uint8); time.sleep(every); seen.append(priv())
    r["nudges"].append({"mib": mib, "every": every, "before": was, "seen": seen, "s": round(time.perf_counter() - t, 2)})
if priv() < r["full"] - 1500: run(fill); keep.clear(); gc.collect()
found = {}
if os.name == "nt":
    lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    for d in ("c10.dll", "torch_cpu.dll", "mimalloc.dll", "mimalloc-redirect.dll"):
        try: h = ctypes.CDLL(os.path.join(lib, d))
        except OSError: continue
        for f in ("mi_collect", "mi_version", "mi_option_set"):
            try: getattr(h, f); found[d + ":" + f] = True
            except AttributeError: pass
    crt = ctypes.CDLL("ucrtbase"); crt._heapmin(); r["after_heapmin"] = priv()
    for k in found:
        if k.endswith("mi_collect"): getattr(ctypes.CDLL(os.path.join(lib, k.split(":")[0])), "mi_collect")(ctypes.c_bool(True)); r["after_mi_collect"] = priv()
r["exports"] = found; r["second_fill_s"] = timed(lambda: run(fill)); r["second_full"] = priv(); keep.clear(); gc.collect(); time.sleep(1); r["second_freed"] = priv()
t = time.perf_counter()
for _ in range(20000): torch.empty(4096)
r["small_20000_s"] = round(time.perf_counter() - t, 3); t = time.perf_counter()
for _ in range(400): torch.zeros(4 << 20)
r["mid_400_s"] = round(time.perf_counter() - t, 3); print(json.dumps(r), flush = True)
