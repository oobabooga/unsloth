"""gfx1151 GDN toy layer: fp32 (default capture) and bf16 (fullgraph) step medians, fp32 fullgraph result."""
import json
import statistics
import sys
import time

import torch


def main(out):
    import unsloth  # noqa: F401
    from unsloth.models import _block_compile as block
    from unsloth.models import _gdn_op as op
    from unsloth_zoo.temporary_patches.fla_vendor import patch_vendor_fla

    patch_vendor_fla()
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    res = {"unsloth_file": block.__file__, "hip": torch.version.hip,
           "arch": torch.cuda.get_device_properties(0).gcnArchName}
    block._route_fla_kernel = lambda: 1
    block._route_gdn_instance = lambda m: setattr(m, "_unsloth_gdn_routed", True)
    block._gdn_routed = lambda m: True
    heads, dim = 8, 128
    width = heads * dim

    class Mixer(torch.nn.Module):
        num_v_heads = num_k_heads = heads
        head_k_dim = head_v_dim = dim

    class ToyDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = Mixer()
            self.scan = block._gdn_chunk_adapter(chunk_gated_delta_rule)

        def forward(self, x, g, beta, cu_seqlens = None):
            q, k, v = x.split(width, dim = -1)
            q, k, v = (t.unflatten(-1, (heads, dim)).contiguous() for t in (q, k, v))
            y, _ = self.scan(q, k, v, g = g, beta = beta, use_qk_l2norm_in_kernel = True, cu_seqlens = cu_seqlens)
            return y

    block._wrap(ToyDecoderLayer, {})
    layer = ToyDecoderLayer().train()
    gen = torch.Generator(device = "cuda").manual_seed(6)

    def inputs(batch, length, dtype):
        x = torch.randn(batch, length, 3 * width, device = "cuda", dtype = dtype, generator = gen)
        g = -0.1 * torch.rand(batch, length, heads, device = "cuda", generator = gen)
        beta = torch.rand(batch, length, heads, device = "cuda", dtype = dtype, generator = gen)
        return tuple(t.requires_grad_() for t in (x, g, beta))

    cuts = torch.tensor([0, 21, 96, 256], device = "cuda", dtype = torch.int32)
    layer(*inputs(1, 256, torch.bfloat16), cu_seqlens = cuts).float().mean().backward()

    def medians(fn, dtype, length = 1024):
        for _ in range(3):
            fn(*inputs(2, length, dtype)).float().sum().backward()
        meds = []
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            times = []
            for _ in range(15):
                args = inputs(2, length, dtype)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn(*args).float().sum().backward()
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            meds.append(statistics.median(times) * 1e3)
        meds.append(round(torch.cuda.max_memory_allocated() / 2**20, 1))  # last entry: peak MiB
        return meds

    torch._dynamo.reset()
    res["fp32_default_ms"] = medians(torch.compile(layer, backend = "inductor", dynamic = True), torch.float32)
    torch._dynamo.reset()
    res["bf16_fullgraph_ms"] = medians(
        torch.compile(layer, backend = "inductor", dynamic = True, fullgraph = True), torch.bfloat16)
    torch._dynamo.reset()
    try:
        compiled = torch.compile(layer, backend = "inductor", dynamic = True, fullgraph = True)
        compiled(*inputs(2, 512, torch.float32)).float().sum().backward()
        torch.cuda.synchronize()
        res["fp32_fullgraph"] = "ok"
        res["fp32_fullgraph_ms"] = medians(compiled, torch.float32)
    except Exception as e:
        res["fp32_fullgraph"] = f"{type(e).__name__}: {str(e)[:200]}"
    res["stats"] = dict(block._GDN_STATS)
    with open(out, "w") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main(sys.argv[1])
