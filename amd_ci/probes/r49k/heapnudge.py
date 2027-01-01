"""One way of asking PyTorch's processor allocator on Windows for its freed memory: arguments MIB COUNT GAP WAIT THREAD. One line of JSON."""
import gc, json, os, sys, threading, time
import psutil, torch
mib, n, gap, wait, thread = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5] == "1"
P = psutil.Process(); priv = lambda: getattr(P.memory_info(), "private", P.memory_info().rss) >> 20; r = {"way": sys.argv[1:], "start": priv()}; keep = []; seen = []
def fill(k = int(os.environ.get("R49K_FILL", "560"))):
    for i in range(k): keep.append(torch.full((2048, 2048 + 8 * (i % 7)), 1.0).to(torch.bfloat16))
def run(f): t = threading.Thread(target = f); t.start(); t.join()
def timed(f): t = time.perf_counter(); f(); return round(time.perf_counter() - t, 3)
def ask():
    for _ in range(n): torch.empty(mib << 20, dtype = torch.uint8); time.sleep(gap) if gap else None; seen.append(priv())
run(fill); r["full"] = priv(); keep.clear(); gc.collect(); time.sleep(wait); r["freed"] = priv(); r["ask_s"] = timed(lambda: run(ask) if thread else ask()); r["seen"] = seen; time.sleep(1); r["after"] = priv(); r["refill_s"] = timed(lambda: run(fill)); print(json.dumps(r), flush = True)
