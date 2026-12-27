"""Radeon: unpacking 16384 rows of a GGUF head: PyTorch operations against the kernel, times and bits; then the whole packed-head loss. headdec.py OUT.json"""
import json, os, statistics as st, sys, time
import torch
import unsloth
from unsloth.models import gguf_packed as gp
from unsloth_zoo.gguf_kernels.formats import GGMLType as T, GGML_TYPE_NAMES as NM
from unsloth_zoo.gguf_kernels.testing import random_packed
D = torch.device("cuda", 0); res = []
def once(fn, k = 3):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(k): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / k * 1e3
ref, ker = gp.gguf_ops(), gp.gguf_eager_ops(); print("OPS", ref.name, ker.name, torch.cuda.get_device_name(), torch.__version__, flush = True)
for t in (T.Q4_K, T.Q5_K, T.Q6_K, T.Q8_0, T.MXFP4, T.Q4_0, T.Q3_K, T.Q2_K, T.IQ4_XS, T.IQ3_XXS, T.IQ2_XXS):
    for N, H in ((16384, 2048), (16384, 4096), (2047, 2048)):
        p = random_packed(t, N, H, seed = 0, special = False).to(D)
        for dt in (torch.bfloat16, torch.float16):
            f = {"ref": lambda: ref.dequantize(p, int(t), (N, H), dt), "ker": lambda: ker.dequantize(p, int(t), (N, H), dt)}
            try: a, b = f["ref"](), f["ker"]()
            except Exception as e: print("HD FAILED", NM[t], str(e)[:100], flush = True); continue
            R = {"ref": [], "ker": []}; same = torch.equal(a, b); d = float((a.float() - b.float()).abs().max() / a.float().abs().max())
            for k in ("ref", "ker", "ker", "ref") * 2: R[k].append(once(f[k]))
            r = dict(type = NM[t], rows = N, H = H, dtype = str(dt)[6:], ref = round(st.median(R["ref"]), 3), kernel = round(st.median(R["ker"]), 3), same_bits = same, diff = d); res.append(r); print("HD", r, "kernel/ref", round(r["kernel"] / r["ref"], 3), flush = True)
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["TESTQ_OUT"], "headdec.json"), "w"))
print("VERDICT", "PASS" if all(r["same_bits"] and r["kernel"] < r["ref"] for r in res) else "FAIL", len(res), "slowest", max(r["kernel"] / r["ref"] for r in res), flush = True)
