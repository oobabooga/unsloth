"""Speed of RAM to GPU copies of ordinary and pinned memory, block by block, as a streamed model does it."""
import json, os, sys, time, torch
import numpy as np
S = torch.cuda.synchronize; out = {}
def rate(srcs, how):
    S(); t = time.perf_counter()
    for x in srcs:
        d = x.to("cuda", non_blocking = how == "nb"); del d
    S(); return round(sum(x.numel() for x in srcs) / (time.perf_counter() - t) / 1e9, 2)
def rate_into(srcs, dst):
    S(); t = time.perf_counter()
    for x in srcs: dst[: x.numel()].copy_(x)
    S(); return round(sum(x.numel() for x in srcs) / (time.perf_counter() - t) / 1e9, 2)
total = int(os.environ.get("TOTAL_MIB", "6144"))
for mib in (4, 16, 32, 64, 256):
    n = total // mib; src = [torch.from_numpy(np.full(mib << 20, i % 251, np.uint8)) for i in range(n)]; dst = torch.empty(mib << 20, dtype = torch.uint8, device = "cuda")
    out[f"pageable_{mib}"] = [rate(src, "") for _ in range(3)]; out[f"pageable_nb_{mib}"] = [rate(src, "nb") for _ in range(2)]; out[f"into_{mib}"] = [rate_into(src, dst) for _ in range(3)]
    pin = torch.empty(mib << 20, dtype = torch.uint8).pin_memory(); S(); t = time.perf_counter()
    for x in src: pin.copy_(x); dst.copy_(pin)
    S(); out[f"bounce_{mib}"] = round(total * 1.048576e-3 / (time.perf_counter() - t), 2); t = time.perf_counter()
    for x in src: dst.copy_(pin)
    S(); out[f"pinned_{mib}"] = round(total * 1.048576e-3 / (time.perf_counter() - t), 2); del src, dst, pin; torch.cuda.empty_cache()
    print("ROW", json.dumps(out), flush = True)
a = torch.randn(4096, 4096, device = "cuda"); S(); t = time.perf_counter()
for _ in range(20): b = a @ a
S(); out["matmul_s"] = round(time.perf_counter() - t, 3); print("ROW", json.dumps(out), flush = True)
