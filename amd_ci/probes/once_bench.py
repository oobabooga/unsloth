"""once_bench.py: Qwen4's last GatedResidual (runs once per step) with LoRA on a card: compiled as Unsloth does, uncompiled, uncompiled with its activations recomputed."""
import json, statistics, sys, time, os, torch
import torch.nn as nn, torch.nn.functional as F
OPT = {"epilogue_fusion": True, "shape_padding": True, "triton.cudagraphs": False}
H, HC, LOW = 2048, 4, 256
class Norm(nn.Module):
    def __init__(s, n, g): super().__init__(); s.weight = nn.Parameter(torch.zeros(n), requires_grad = False); s.g = g
    def forward(s, x):
        y = x.float(); y = y.reshape(*y.shape[:-1], -1, s.g); y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim = True) + 1e-6)).flatten(-2)
        return (y * (1.0 + s.weight.float())).type_as(x)
class Lora(nn.Module):
    def __init__(s, a, b, dt): super().__init__(); s.weight = nn.Parameter(torch.randn(b, a, dtype = dt) * .02, requires_grad = False); s.A = nn.Parameter(torch.randn(16, a) * .01); s.B = nn.Parameter(torch.zeros(b, 16)); s.scaling = 1.0
    def forward(s, x): return F.linear(x, s.weight) + (F.linear(F.linear(x.to(s.A.dtype), s.A), s.B) * s.scaling).to(x.dtype)
class Mixer(nn.Module):
    def __init__(s, dt): super().__init__(); s.hc_norm = Norm(H * HC, H); s.down = Lora(H * HC, LOW, dt); s.up = Lora(LOW, H * HC, dt)
    def forward(s, x):
        n = s.hc_norm(x); m = F.silu(s.down(n) / HC); m = torch.sigmoid(s.up(m)).unflatten(-1, (HC, H))
        return (m * n.unflatten(-1, (HC, H))).mean(dim = -2)
dt = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation = False) else torch.float16
print("CARD", torch.cuda.get_device_name(0), torch.__version__, flush = True)
from torch.utils.checkpoint import checkpoint
for T in (2048, 8192):
    for name in ("compiled", "plain", "again", "again", "plain", "compiled"):
        torch.manual_seed(0); m = Mixer(dt).cuda(); x = torch.randn(1, T, H * HC, device = "cuda", dtype = dt).requires_grad_()
        f = torch.compile(m, dynamic = True, fullgraph = False, options = OPT) if name == "compiled" else (lambda x, m = m: checkpoint(m, x, use_reentrant = False)) if name == "again" else m
        def one():
            for p in m.parameters(): p.grad = None
            x.grad = None; f(x).float().sum().backward()
        torch.cuda.synchronize(); t = time.time(); one(); torch.cuda.synchronize(); first = time.time() - t; ms = []
        for _ in range(40): torch.cuda.synchronize(); t = time.perf_counter(); one(); torch.cuda.synchronize(); ms.append((time.perf_counter() - t) * 1e3)
        for p in m.parameters(): p.grad = None
        x.grad = None; torch.cuda.synchronize(); b = torch.cuda.memory_allocated(); o = f(x); held = (torch.cuda.memory_allocated() - b) / 2**20; torch.cuda.reset_peak_memory_stats(); o.float().sum().backward(); peak = (torch.cuda.max_memory_allocated() - b) / 2**20; del o
        print("ONCE", json.dumps(dict(arm = name, tokens = T, first_s = round(first, 2), step_ms = round(statistics.median(ms), 2), held_mb = round(held, 1), peak_mb = round(peak, 1))), flush = True); del m, x, f; torch.cuda.empty_cache()
print("ALLDONE", flush = True)
