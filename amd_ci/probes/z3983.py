import argparse
import json
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser()
for arg in ("state", "checkout", "out"):
    p.add_argument("--" + arg)
args = p.parse_args()
os.environ["FLA_TILELANG"] = "0"
path = Path(args.checkout).resolve() / "unsloth_zoo" / "_vendored"
sys.path.insert(0, str(path))
import torch
import triton
from fla.ops.common import chunk_o as c
from fla.ops.simple_gla import chunk_simple_gla
assert Path(c.__file__).resolve().is_relative_to(path)

results = {}
for dtype in (torch.float16, torch.bfloat16):
    h = torch.full((1, 1, 1, 64, 64), 1 / 64, device="cuda", dtype=dtype)
    for x, scale in ((32, .125), (24, 2.), (24, -2.)):
        big = torch.full((1, 3, 1, 64), x, device="cuda", dtype=dtype)
        small = torch.full_like(big, .125)
        o = c.chunk_fwd_o(big, big, small, h, scale=scale)
        dq, dk, _, _ = c.chunk_bwd_dqkwg(small, small, big, big, h, h, scale=scale)
        local = torch.arange(1, 4) * (64 * x * x * scale * .125)
        errors = []
        for got, ref in ((o,local+x*scale),(dq,local+x*scale),(dk,local.flip(0)+x)):
            assert got.is_cuda
            errors.append(int((got[0,:,0].cpu() != ref.to(dtype)[:,None]).sum()))
        results[str(dtype)+"/"+str(scale)] = errors

torch.manual_seed(3407)
inputs = [torch.randn(1, 69, 2, 64, device="cuda", dtype=torch.float16, requires_grad=True) for _ in range(3)]
do = torch.randn_like(inputs[0])
q,k,v = [t.detach().transpose(1,2).double().cpu().requires_grad_() for t in inputs]
ref = ((q @ k.mT).tril() * .125) @ v
grads = torch.autograd.grad(ref, (q,k,v), do.transpose(1,2).double().cpu())
out = chunk_simple_gla(*inputs)[0]
got = torch.autograd.grad(out, inputs, do)
rel = [float((a.detach().transpose(1,2).double().cpu()-b.detach()).norm()/b.detach().norm()) for a,b in zip((out,*got),(ref,*grads))]
Path(args.out).write_text(json.dumps(dict(hip=torch.version.hip,torch=torch.__version__,triton=triton.__version__,cases=results,rel=rel)),encoding="utf-8")
