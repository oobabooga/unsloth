# torch's flex_attention compiled with a symbolic length on Radeon, gradients against float64 maths; FIX=1 repairs the unsafe dual instructions. No Unsloth import.
import importlib.util, os, sys, torch, time
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
if os.environ["UNSLOTH_TRITON_DUAL_ISSUE_FIX"] == "1":
    s = importlib.util.spec_from_file_location("_d", os.environ["CORE"] + "/unsloth/_triton_dual_issue.py"); D = importlib.util.module_from_spec(s); s.loader.exec_module(D); print("INSTALL", D.install(), D.install_in_torch_compile(["gfx1151"]))
torch.manual_seed(0); dev = "cuda"
def causal(b, h, q, k): return q >= k
def ref(q, k, v, w):
    q, k, v = (x.detach().double().requires_grad_() for x in (q, k, v)); a = (q @ k.mT / q.shape[-1] ** .5).masked_fill(~torch.ones(q.shape[2], q.shape[2], dtype = torch.bool, device = dev).tril(), float("-inf")).softmax(-1) @ v
    (a * w.double()).sum().backward(); return [a.detach(), q.grad, k.grad, v.grad]
for hd, H in ((32, 4), (64, 4), (128, 4), (256, 4)):
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        for tiles in (None, "64"):
            opts = dict(kernel_options = {f"bwd_{n}": 64 for n in ("BLOCK_M1", "BLOCK_N1", "BLOCK_M2", "BLOCK_N2")}) if tiles else {}
            f = torch.compile(lambda q, k, v, m: flex_attention(q, k, v, block_mask = m, **opts), dynamic = True); bad, worst, n = 0, 0.0, 0
            try:
                for L in (32, 24, 40, 256, 333, 128, 700, 384, 1024, 24, 97):
                    q, k, v = (torch.randn(2, H, L, hd, device = dev, dtype = dt).requires_grad_() for _ in range(3)); w = torch.randn(2, H, L, hd, device = dev, dtype = dt); m = create_block_mask(causal, None, None, L, L, device = dev)
                    o = f(q, k, v, m); (o * w).sum().backward(); torch.cuda.synchronize(); got = [o.detach(), q.grad, k.grad, v.grad]; want = ref(q, k, v, w); n += 1
                    e = max(float((a.double() - b).norm() / b.norm()) for a, b in zip(got, want)); fin = all(bool(torch.isfinite(a).all()) for a in got); bad += (not fin) or e > (1e-4 if dt is torch.float32 else 5e-2); worst = max(worst, e if e == e else float("inf"))
                print("FLEX", hd, str(dt)[6:], "tiles", tiles, "wrong", bad, "of", n, "worst", f"{worst:.2e}", flush = True)
            except Exception as x: print("FLEX", hd, str(dt)[6:], "tiles", tiles, "after", n, type(x).__name__, str(x).split("\n")[0][:140], flush = True)
