"""A second program that really uses --gib GiB of GPU memory all the time: Windows counts it against the limit all programs share. Writes the time to --beat after every use: no fresh beat = the hold is gone."""
import argparse, time, torch
from winmem import die_with_parent
p = argparse.ArgumentParser(); p.add_argument("--gib", type = int, required = True); p.add_argument("--beat", required = True); p.add_argument("--every", type = float, default = 0.2); a = p.parse_args(); die_with_parent()
k = [torch.zeros((1 << 30) // 4, device = "cuda") for _ in range(a.gib)]; e = [x[:: 1 << 20] for x in k]; torch._foreach_add_(e, 1.0); torch.cuda.synchronize(); print("READY", flush = True); n = 1
while True:
    try: torch._foreach_add_(e, 1.0); torch.cuda.synchronize(); n += 1
    except Exception as x: print("HOLDER DIED after", n, str(x)[:200], flush = True); time.sleep(36000)
    if n % 5 == 0 and float(e[0][0]) != n: print("HOLDER WRONG at", n, float(e[0][0]), flush = True); time.sleep(36000)
    open(a.beat, "w").write(f"{time.time()} {n}"); time.sleep(a.every)
