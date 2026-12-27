"""Packed GGUF layer + LoRA outside training on Radeon: LoRA after the rounded product (main) against inside (unsloth #27428).
evshare.py OUT.json ; per layer and row count: share of a 0.02% LoRA that arrives, ms in turns old new new old"""
import collections, json, os, statistics as st, sys, time
OUT = sys.argv[1]; T0 = time.time(); LIMIT = float(os.environ.get("LIMIT_S", 1100))
import unsloth, torch, unsloth_zoo
from unsloth import FastModel
from peft import LoraConfig
from peft.tuners.lora.layer import Linear
from unsloth.models import gguf_packed as gp
from unsloth_zoo.gguf_kernels.testing import random_packed
from unsloth_zoo.compiler import patch_lora_forwards; patch_lora_forwards({}); assert "lora_first_forward" in Linear.forward.__code__.co_names
C = torch.cuda; dev = "cuda" if C.is_available() else "cpu"; card = dev == "cuda"; BF = torch.bfloat16; Q = dict(Q8_0 = 8, Q3_K = 11, Q4_K = 12, Q5_K = 13, Q6_K = 14, IQ4_XS = 23)
LAYERS = [("Q4_K", 2560, 2048, 0), ("Q4_K", 2560, 10240, 0), ("Q4_K", 10240, 2560, 0), ("Q4_K", 4096, 4096, 1), ("Q5_K", 2560, 2048, 0), ("Q5_K", 3072, 9216, 0), ("Q6_K", 2560, 10240, 0), ("Q6_K", 10240, 2560, 0), ("Q8_0", 2560, 2048, 0), ("Q8_0", 3072, 9216, 0), ("Q8_0", 9216, 3072, 1), ("Q3_K", 4096, 4096, 0), ("IQ4_XS", 4096, 4096, 0)]
if os.environ.get("SMALL"): LAYERS = [(t, 256, 512, p) for t, k, n, p in LAYERS]
sync = C.synchronize if card else (lambda: None); res = []
print("EV", torch.__version__, C.get_device_name() if card else "cpu", unsloth_zoo.__file__, "ON_ROCM", gp._ON_ROCM, flush = True)
def med(v): return st.median(v)
with torch.no_grad():
    for t, K, N, perm in LAYERS:
        g = torch.Generator().manual_seed(2); w = random_packed(Q[t], N, K, seed = 3, special = False).reshape(N, -1).contiguous().to(dev)
        base = gp.UnslothGGUFLinear.from_packed(w, Q[t], K, N, input_permutation = torch.randperm(K, generator = g).to(dev) if perm else None, compute_dtype = BF)
        m = Linear(base, "default", config = LoraConfig(r = 16, lora_alpha = 16), r = 16, lora_alpha = 16).to(dev).eval(); A, B = m.lora_A["default"].weight, m.lora_B["default"].weight; A.normal_(std = K ** -.5); B.normal_()
        for rows in (2, 128, 1024, 4096):
            if time.time() - T0 > LIMIT: print("EV LIMIT"); break
            x = torch.randn(1, rows, K, device = dev, dtype = BF); b = base(x).float(); sg = (x.float() @ A.float().T) @ B.float().T; B.mul_(2e-4 * b.norm() / sg.norm()); sg = (x.float() @ A.float().T) @ B.float().T; d = {}; tt = {0: [], 1: []}
            for arm in (0, 1):
                gp._ON_ROCM = not arm; m(x); y = m(x).float(); d[arm] = round((((y - b) * sg).double().sum() / sg.double().square().sum()).item(), 3)
            sync(); s = time.perf_counter(); [m(x) for _ in range(5)]; sync(); n = max(3, int(.03 / max((time.perf_counter() - s) / 5, 1e-6)))
            for r in range(6):
                for arm in ((0, 1, 1, 0) if r % 2 else (1, 0, 0, 1)):
                    gp._ON_ROCM = not arm; m(x); sync(); s = time.perf_counter(); [m(x) for _ in range(n)]; sync(); tt[arm].append((time.perf_counter() - s) / n * 1e6)
            o = dict(type = t, K = K, N = N, perm = perm, rows = rows, share_old = d[0], share_new = d[1], us_old = round(med(tt[0]), 1), us_new = round(med(tt[1]), 1), ratio = round(med(tt[1]) / med(tt[0]), 3), aa = round(med(tt[0][::2]) / med(tt[0][1::2]), 3)); res.append(o); print("EV", *[f"{k}={v}" for k, v in o.items()], flush = True); json.dump(res, open(OUT, "w"))
        del m, base, w
print("EVDONE", len(res), flush = True)
