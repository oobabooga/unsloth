#!/usr/bin/env python3
"""One cell: compile a frozen-base + LoRA grouped GEMM block (dynamic=True, fullgraph, inductor) and run it across the
forced Triton row cutoff (UNSLOTH_MOE_GROUPED_TRITON=1, MAX_ROWS=16, E=4: Triton up to 64 rows). Records the number of
Dynamo frames compiled, the recompile reasons, Triton engagement per call and parity with eager. Observes only."""
import argparse, json, os, sys, time, traceback

ap = argparse.ArgumentParser()
ap.add_argument("--out", required = True)
args = ap.parse_args()
R = {"stage": "start", "env": {k: os.environ.get(k) for k in (
    "TORCHINDUCTOR_FX_GRAPH_CACHE", "TORCHINDUCTOR_AUTOGRAD_CACHE", "TORCHINDUCTOR_CACHE_DIR",
    "UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS")}}


def dump():
    with open(args.out, "w") as f:
        json.dump(R, f, indent = 1, default = str)


try:
    import torch
    import unsloth_zoo
    from unsloth_zoo.temporary_patches import moe_utils as MU
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG
    from torch._dynamo.testing import CompileCounterWithBackend
    import torch._inductor.config as ic
    p = torch.cuda.get_device_properties(0)
    R.update(zoo_file = unsloth_zoo.__file__, torch = torch.__version__, hip = torch.version.hip,
             device = {"name": p.name, "arch": getattr(p, "gcnArchName", None)},
             fx_graph_cache = ic.fx_graph_cache, has_symint_gate = "not isinstance(M, int)" in open(MU.__file__).read())
    R["stage"] = "imported"; dump()

    def block(x, base, a, b, offs):
        y = MU._grouped_mm_with_backward_fix(x, base.transpose(-2, -1), offs)
        h = MU._grouped_mm_with_backward_fix(x, a, offs)
        return y + 2.0 * MU._grouped_mm_with_backward_fix(h, b, offs)

    def case(counts, seed = 0):
        g = torch.Generator(device = "cpu").manual_seed(seed)
        E, K, N, Rk = len(counts), 64, 96, 16
        c = torch.tensor(counts)
        x = torch.randn(int(c.sum()), K, generator = g).to("cuda", torch.bfloat16)
        base = (torch.randn(E, N, K, generator = g) * 0.1).to("cuda", torch.bfloat16)
        a = (torch.randn(E, K, Rk, generator = g) * 0.1).to("cuda", torch.bfloat16)
        b = (torch.randn(E, Rk, N, generator = g) * 0.1).to("cuda", torch.bfloat16)
        return x, base, a, b, c.cumsum(0).to("cuda", torch.int32)

    def run(fn, cs):
        x, base, a, b, offs = cs
        x = x.clone().requires_grad_(True); a = a.clone().requires_grad_(True); b = b.clone().requires_grad_(True)
        y = fn(x, base, a, b, offs)
        y.float().square().sum().backward()
        return y.detach(), x.grad, a.grad, b.grad

    for counts in ([8, 0, 20, 12], [40, 0, 50, 20]):
        run(block, case(counts))
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("inductor")
    compiled = torch.compile(block, fullgraph = True, dynamic = True, backend = counter)
    seen = []
    t0 = time.time()
    for counts in ([8, 0, 20, 12], [10, 5, 20, 12], [16, 16, 16, 16], [40, 0, 50, 20], [60, 10, 50, 30], [9, 3, 7, 11]):
        cs = case(counts)
        before = MG.GENERIC_CALLS["gemm"]
        out = run(compiled, cs)
        engaged = MG.GENERIC_CALLS["gemm"] > before
        ref = run(block, cs)
        close = all(torch.allclose(o.float(), r.float(), rtol = 2e-2, atol = 2e-2) for o, r in zip(out, ref))
        seen.append({"rows": sum(counts), "engaged": engaged, "expect_engaged": sum(counts) <= 64, "close": close})
    from torch._dynamo.utils import guard_failures
    R.update(frames = counter.frame_count, seen = seen, seconds = round(time.time() - t0, 2),
             guard_failures = {k.co_name: [str(v) for v in vs] for k, vs in guard_failures.items()}, stage = "done")
except Exception as exc:  # noqa: BLE001
    R["error"] = repr(exc)[:1000]
    R["traceback"] = traceback.format_exc()[-3000:]
dump()
