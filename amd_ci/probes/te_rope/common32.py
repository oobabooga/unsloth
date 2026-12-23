"""fp32 compute over bf16 weights: each block is widened (exactly) only while it runs, so a 7B model fits a 24 GB card."""
import torch
def fp32_compute(model, blocks):
    ids = set()
    def pre(m, a, kw=None):
        for p in m.parameters():
            p._narrow = p.data; p.data = p.data.float()
    def post(m, a, out):
        for p in m.parameters():
            p.data = p._narrow; del p._narrow
    for b in blocks:
        ids |= {id(p) for p in b.parameters()}
        b.register_forward_pre_hook(pre); b.register_forward_hook(post)
    for p in model.parameters():
        if id(p) not in ids and p.is_floating_point():
            p.data = p.data.float()
    return model
