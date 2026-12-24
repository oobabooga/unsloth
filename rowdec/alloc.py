"""Seconds to take card memory in a new process. usage: alloc.py MODE MODEL   MODE: each | 64 | 256 | 1024 | one, +busy = a thread that holds the interpreter lock runs beside, +fill = write it once after, +again = give back and take again, +sdma = copy from pinned RAM after"""
import json, os, sys, threading, time
mode, model = sys.argv[1:3]; S = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sizes.json")))[model]; T = time.perf_counter
import torch
torch.zeros(1, device="cuda"); torch.cuda.synchronize(); tot = sum(S); k = mode.split("+")[0]
if k == "each": L = S
elif k == "one": L = [tot]
else: c = int(k) << 20; L = [c] * -(-tot // c)
R = {"mode": mode, "model": model, "blocks": len(L), "gib": round(tot / 2**30, 2)}; stop = [False]; n = [0]
def spin():
    while not stop[0]: n[0] += 1
def take():
    t = T(); x = [torch.empty(b, dtype=torch.uint8, device="cuda") for b in L]; return x, round(T() - t, 2)
if "busy" in mode:
    box = []; h = threading.Thread(target=lambda: box.append(take())); t = T(); h.start()
    while h.is_alive(): n[0] += 1
    x, R["take_s"] = box[0]; R["spins_per_s"] = round(n[0] / (T() - t)); n[0] = 0; t = T()
    while T() - t < 1: n[0] += 1
    R["spins_alone"] = n[0]
else: x, R["take_s"] = take()
t = T(); [b.zero_() for b in x]; torch.cuda.synchronize(); R["fill1_s"] = round(T() - t, 2); t = T(); [b.zero_() for b in x]; torch.cuda.synchronize(); R["fill2_s"] = round(T() - t, 2)
t = T(); del x; R["del_s"] = round(T() - t, 3); t = T(); y = [torch.empty(b, dtype=torch.uint8, device="cuda") for b in S]; R["from_cache_s"] = round(T() - t, 3); R["reserved_gib"] = round(torch.cuda.memory_reserved() / 2**30, 2); del y
t = T(); torch.cuda.empty_cache(); R["give_back_s"] = round(T() - t, 2); x, R["take_again_s"] = take()
print("ALLOC " + json.dumps(R), flush=True)
