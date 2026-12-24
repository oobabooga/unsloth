"""First call against later calls of ordinary PyTorch operations in a new process, nothing of Studio in it. usage: micro.py [group ...]"""
import json, os, sys, time
T0 = time.perf_counter(); import torch; imp = time.perf_counter() - T0
import torch.nn.functional as F
R, tot = [], [0.0]


def go(name, fn, n=3):
    t = []
    for _ in range(n):
        a = time.perf_counter(); r = fn(); torch.cuda.synchronize(); t.append((time.perf_counter() - a) * 1e3); del r
    R.append((name, round(t[0], 1), round(min(t[1:]), 1))); tot[0] += t[0] - min(t[1:])


go("init", lambda: torch.zeros(1, device="cuda")); d = dict(device="cuda", dtype=torch.bfloat16)
x = torch.randn(1, 4096, 3840, **d); w = torch.randn(3840, 3840, **d); w2 = torch.randn(10240, 3840, **d)
go("linear 3840", lambda: F.linear(x, w)); go("linear 10240", lambda: F.linear(x, w2)); go("linear again shape 1056", lambda: F.linear(x[:, :1056], w))
go("layer_norm", lambda: F.layer_norm(x, (3840,))); go("rms", lambda: x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(x.dtype))
go("silu", lambda: F.silu(x)); go("gelu", lambda: F.gelu(x)); go("add", lambda: x + x); go("mul scalar", lambda: x * 1.5); go("addcmul", lambda: torch.addcmul(x, x, x))
q = x.view(1, 4096, 30, 128).transpose(1, 2); go("sdpa", lambda: F.scaled_dot_product_attention(q, q, q))
m = torch.ones(1, 1, 4096, 4096, dtype=torch.bool, device="cuda"); go("sdpa mask", lambda: F.scaled_dot_product_attention(q, q, q, attn_mask=m))
go("cat", lambda: torch.cat([x, x], 1)); go("index", lambda: x[:, torch.arange(0, 4096, 2, device="cuda")]); go("embedding", lambda: F.embedding(torch.arange(512, device="cuda"), w2))
go("polar", lambda: torch.polar(torch.ones(4096, 64, device="cuda"), torch.ones(4096, 64, device="cuda"))); go("complex mul", lambda: torch.view_as_complex(x[..., :128].float().reshape(1, 4096, 64, 2)) * torch.ones(4096, 64, device="cuda", dtype=torch.complex64))
i8 = torch.randint(-127, 127, (3840, 3840), dtype=torch.int8, device="cuda"); go("int8 to bf16", lambda: i8.to(torch.bfloat16)); go("randn", lambda: torch.randn(1, 16, 128, 128, **d)); go("norm", lambda: torch.linalg.vector_norm(x.float())); go("softmax", lambda: x.softmax(-1)); go("item", lambda: x.sum().item())
mid = tot[0]
with torch.no_grad(), torch.backends.cudnn.flags(enabled=os.environ.get("MICRO_NO_MIOPEN") != "1"):
    for ch, s in ((512, 128), (512, 256), (512, 512), (256, 512), (256, 1024), (128, 1024)):
        c = torch.randn(1, ch, s, s, **d); k = torch.randn(ch, ch, 3, 3, **d); go(f"conv {ch} {s}", lambda: F.conv2d(c, k, padding=1)); go(f"group_norm {ch} {s}", lambda: F.group_norm(c, 32)); go(f"upsample {ch} {s}", lambda: F.interpolate(c, scale_factor=2.0, mode="nearest"), 2) if s < 1024 else None
print("MICRO " + json.dumps({"tag": os.environ.get("MICRO_TAG"), "import_s": round(imp, 2), "extra_ms_ops": round(mid), "extra_ms_conv": round(tot[0] - mid), "total_s": round(time.perf_counter() - T0, 2), "rows": [r for r in R if r[1] - r[2] > 15]}), flush=True)
