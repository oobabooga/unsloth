"""Radeon: LoRA B of packed experts, PEFT's order to one block per expert and its gradient back: index_select against the tiled kernel. lorab.py OUT.json"""
import json, os, statistics as st, sys, time
os.environ["UNSLOTH_MOE_TRITON_TRANSPOSE"] = "1"; os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
import torch
from unsloth_zoo.temporary_patches import moe_utils as MU, moe_weight_transpose as WT
WT.is_rocm_torch = lambda *a: False   # the switch of the branch, on any tree
D = torch.device("cuda", 0); res = []; OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ["TESTQ_OUT"], "lorab.json")
print("CARD", torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).gcnArchName, torch.__version__, "declines", WT._lora_b_decline(torch.zeros(64, 64 * 4, device = D), 64, 4, 64), flush = True)
def once(fn, k):
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(k): fn()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / k * 1e3
for name, dim, E in (("nemochonk up", 768, 512), ("nemochonk down", 4096, 512), ("q38 up", 640, 512), ("q38 down", 2560, 512), ("qwen4 up", 512, 256), ("qwen4 down", 2048, 256), ("gemma up", 1408, 128), ("gemma down", 2816, 128), ("gpt-oss up", 5760, 32), ("gpt-oss down", 2880, 32), ("mixtral", 6144, 8)):
    for R in (8, 16, 64) if E < 512 else (8, 16):
        for dt in (torch.float32, torch.bfloat16) if R == 16 else (torch.float32,):
            B = torch.randn(dim, E * R, device = D, dtype = dt).requires_grad_(); g = torch.randn(E, R, dim, device = D, dtype = dt)
            def fwd(on): os.environ["UNSLOTH_MOE_TRITON_TRANSPOSE"] = "1" if on else "0"; return MU._ExpertMajorGroupedOperand.apply(B, E, R, MU.LORA_B_LAYOUT_RANK_MAJOR)
            def both(on): B.grad = None; fwd(on).backward(g)
            a, b = fwd(0), fwd(1); same = torch.equal(a, b); both(0); ga = B.grad.clone(); both(1); same_g = torch.equal(ga, B.grad); del a, b, ga
            T = {(f, on): [] for f in ("fwd", "all") for on in (0, 1)}; F = {"fwd": lambda on: fwd(on), "all": both}
            for f in F:
                k = max(2, min(20, int(20 / once(lambda: F[f](0), 1))))
                for on in (0, 1, 1, 0, 0, 1, 1, 0): T[f, on].append(once(lambda: F[f](on), k))
            m = {k: st.median(v) for k, v in T.items()}; r = dict(case = name, dim = dim, E = E, R = R, dtype = str(dt)[6:], fwd = [round(m["fwd", 0], 3), round(m["fwd", 1], 3)], with_grad = [round(m["all", 0], 3), round(m["all", 1], 3)], same = same, same_grad = same_g); res.append(r); print("CK LB", r, "new/old", round(m["fwd", 1] / m["fwd", 0], 3), round(m["all", 1] / m["all", 0], 3), flush = True); json.dump(res, open(OUT, "w"))
            del B, g; torch.cuda.empty_cache()
print("VERDICT", "PASS" if all(r["same"] and r["same_grad"] for r in res) else "FAIL", len(res), "worst with gradient", max(r["with_grad"][1] / r["with_grad"][0] for r in res), WT.MOE_WEIGHT_TRANSPOSE_STATS, WT._LORA_B_FAILED, flush = True)
