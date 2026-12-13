#!/usr/bin/env python3
"""WG2 diag: torch AdamW (CPU, single tensor path) on a whole 1-D tensor vs on its torch.chunk row shards, plus
per-op isolation. usage: wg2_adamw.py OUT.json"""
import json, sys
import torch
from torch.optim.adamw import adamw

torch.set_num_threads(1)
res = {"torch": torch.__version__, "cap": torch.backends.cpu.get_cpu_capability()}


def run(p, gs):
    ea, es, st = torch.zeros_like(p), torch.zeros_like(p), torch.tensor(0.0)
    for g in gs:
        adamw([p], [g], [ea], [es], [], [st], foreach = False, capturable = False, differentiable = False, fused = None,
              grad_scale = None, found_inf = None, has_complex = False, amsgrad = False, beta1 = 0.9, beta2 = 0.999,
              lr = 0.02, weight_decay = 0.1, eps = 1e-8, maximize = False)
    return p


for n in (24, 40, 48, 64, 96, 100):
    for world in (2, 3, 4):
        g0 = torch.Generator().manual_seed(n)
        p0 = torch.randn(n, generator = g0) * 0.1
        gs = [torch.randn(n, generator = g0) for _ in range(3)]
        whole = run(p0.clone(), gs)
        parts = [run(c.clone(), [g.chunk(world)[i].clone() for g in gs]) for i, c in enumerate(p0.chunk(world))]
        sh = torch.cat(parts)
        res[f"adamw_{n}_w{world}"] = dict(equal = torch.equal(whole, sh),
                                          bad = (whole != sh).nonzero().flatten().tolist()[:40],
                                          sizes = [c.numel() for c in p0.chunk(world)])
# per-op: whole vs two halves
g0 = torch.Generator().manual_seed(1)
a, b, c = (torch.randn(48, generator = g0) for _ in range(3))
c = c.abs() + 0.1
ops = {
    "mul_scalar": lambda x, y, z: x.mul_(0.998),
    "lerp_": lambda x, y, z: x.lerp_(y, 0.1),
    "mul_addcmul": lambda x, y, z: x.mul_(0.999).addcmul_(y, y, value = 0.001),
    "sqrt_div_add": lambda x, y, z: x.abs().sqrt().div_(0.03).add_(1e-8),
    "addcdiv_": lambda x, y, z: x.addcdiv_(y, z, value = -0.02),
    "add_alpha": lambda x, y, z: x.add_(y, alpha = -0.02),
}
for name, f in ops.items():
    w = f(a.clone(), b, c)
    h = torch.cat([f(a[:24].clone(), b[:24].clone(), c[:24].clone()), f(a[24:].clone(), b[24:].clone(), c[24:].clone())])
    res[f"op_{name}"] = dict(equal = torch.equal(w, h), bad = (w != h).nonzero().flatten().tolist()[:40])
for n, world in ((168, 3), (168, 2), (168, 4), (1568, 2), (1568, 3)):
    g0 = torch.Generator().manual_seed(n)
    b, g = torch.randn(n, generator = g0), torch.randn(n, generator = g0)
    w = b.clone(); torch._foreach_lerp_([w], [g], 0.05)
    h = torch.cat([x for x in [c.clone() for c in b.chunk(-(-n // (-(-n // world))))]])
    parts = []
    size = -(-n // world)
    for i in range(world):
        lo, hi = min(i * size, n), min((i + 1) * size, n)
        x = b[lo:hi].clone(); torch._foreach_lerp_([x], [g[lo:hi].clone()], 0.05); parts.append(x)
    h = torch.cat(parts)
    res[f"lerp_{n}_w{world}"] = dict(equal = torch.equal(w, h), bad = (w != h).nonzero().flatten().tolist()[:40])
json.dump(res, open(sys.argv[1], "w"), indent = 1)
print(json.dumps(res))
