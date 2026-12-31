"""PyTorch's attention call at growing numbers of tokens against the exact answer: 32 bits, a few heads and queries, on the processor."""
import json, sys, time
import torch
from torch.nn.attention import SDPBackend as SB, sdpa_kernel
import torch.nn.functional as F
g = json.loads(sys.argv[1]); gen = torch.Generator("cpu").manual_seed(3)
print("ROW " + json.dumps({"torch": torch.__version__, "hip": str(torch.version.hip), "card": torch.cuda.get_device_name(0)}), flush = True)
def err(e, p): e, p = e.double(), p.double(); return [float(f"{float((e - p).norm() / p.norm()):.2e}"), float(f"{float((e * p).sum() / (p * p).sum()) - 1:.2e}")]
for heads, dim, tokens in g["shapes"]:
    # Queries and keys share a part, so the weights are uneven, as in a real model.
    base = torch.randn(1, heads, tokens, dim, generator = gen); q = (base + 0.7 * torch.randn(base.shape, generator = gen)) * 0.8; k = (base + 0.7 * torch.randn(base.shape, generator = gen)) * 0.8; v = torch.randn(base.shape, generator = gen) + 0.3 * base
    rows = torch.linspace(0, tokens - 1, min(tokens, 256)).long()
    for dt in g["dtypes"]:
        T = [z.to(getattr(torch, dt)) for z in (q, k, v)]; use = [0, heads - 1]; e_ = [z[0, use].float() for z in T]
        exact = torch.softmax(e_[0][:, rows] @ e_[1].transpose(-1, -2) / dim ** 0.5, -1) @ e_[2]; card = [z.cuda() for z in T]; r = {}
        for name in ("default", "FLASH_ATTENTION", "EFFICIENT_ATTENTION", "MATH"):
            try:
                t = time.time()
                with torch.inference_mode():
                    if name == "default": o = F.scaled_dot_product_attention(*card)
                    else:
                        with sdpa_kernel([getattr(SB, name)]): o = F.scaled_dot_product_attention(*card)
                    o = o[0, use][:, rows.cuda()].float().cpu()
                r[name] = err(o, exact) + [round(time.time() - t, 2)]
            except Exception as x: r[name] = str(x).split("\n")[0][:70]; torch.cuda.empty_cache()
        print("ROW " + json.dumps({"heads": heads, "dim": dim, "tokens": tokens, "dtype": dt, **r}), flush = True); del card; torch.cuda.empty_cache()
