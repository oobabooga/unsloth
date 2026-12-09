#!/usr/bin/env python3
"""Control for tests/test_block_swap.py::test_compiled_layers_match_eager_with_swap: the same compiled-vs-eager
bitwise check WITHOUT BlockSwap, then WITH it. Usage: og1_compile_ctl.py ZOO_CHECKOUT OUT.json"""
import json, os, sys
co, outp = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(co, "tests"))
import torch
from torch import _dynamo
import test_block_swap as T
R = {}
for arm in ("no_swap", "swap"):
    try:
        torch.manual_seed(0)
        blocks = torch.nn.ModuleList([T._XBlock(64) for _ in range(4)]).cuda()
        for p in blocks.parameters():
            p.requires_grad_(False)
        x = torch.randn(2, 64, device = "cuda"); enc = torch.randn(2, 64, device = "cuda")
        with torch.no_grad():
            ref = x
            for b in blocks:
                ref = b(ref, enc)
        _dynamo.reset()
        sw = T.BlockSwap(blocks, [1, 3], prefetch_depth = 1) if arm == "swap" else None
        for b in blocks:
            b.compile()
        eq, mad = [], []
        with torch.no_grad():
            for _ in range(3):
                out = x
                for b in blocks:
                    out = b(out, enc)
                eq.append(bool(torch.equal(out, ref))); mad.append(float((out - ref).abs().max()))
        R[arm] = {"equal": eq, "max_abs_diff": mad}
        if sw is not None:
            sw.remove()
    except Exception as e:  # noqa: BLE001
        R[arm] = {"error": repr(e)[:1500]}
json.dump(R, open(outp, "w"))
