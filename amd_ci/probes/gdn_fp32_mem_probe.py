#!/usr/bin/env python3
"""Observe peak memory and step time of a compiled gated-delta toy layer on gfx11, fp32 and bf16.

Per state: the toy decoder layer of tests/test_gdn_rocm_fp32_gpu.py (block adapter around fla's
chunk_gated_delta_rule, zoo's fp32 torch path on gfx11), warmed with a bf16 packed call, then for
each (dtype, layout, capture) one compile, one warm fwd+bwd, and measured fwd+bwd calls:
peak = max_memory_allocated - memory_allocated just before the call (inputs and dy allocated before).
Observes only; criteria/gdn_fp32_mem.py judges.

  python gdn_fp32_mem_probe.py --state base --checkout states/base --out obs.json
"""

import argparse
import json
import statistics
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required = True)
    ap.add_argument("--checkout", required = True)
    ap.add_argument("--out", required = True)
    a = ap.parse_args()
    sys.path.insert(0, a.checkout)
    obs = {"state": a.state, "checkout": a.checkout, "runs": {}}
    try:
        run(obs)
    except Exception:
        obs["setup_error"] = traceback.format_exc()[-3000:]
    with open(a.out, "w", encoding = "utf-8") as f:
        json.dump(obs, f, indent = 1)


def run(obs):
    import os
    os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
    import torch
    obs["torch"] = torch.__version__
    obs["hip"] = getattr(torch.version, "hip", None)
    obs["gpu_available"] = torch.cuda.is_available()
    if not obs["gpu_available"]:
        return
    obs["arch"] = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""))
    import unsloth  # noqa: F401
    obs["unsloth_file"] = unsloth.__file__
    from unsloth.models import _block_compile as block
    from unsloth.models import _gdn_op as op
    from unsloth_zoo.temporary_patches.fla_vendor import patch_vendor_fla

    patch_vendor_fla()
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    op._FLA = None
    op._VARLEN = [False]
    op._DENSE = [None]
    for name, value in (("_GDN_OP", [None]), ("_GDN_VARLEN", [False]), ("_GDN_DENSE", [True]),
                        ("_GDN_DENSE_INPUTS", [None])):
        if hasattr(block, name):
            setattr(block, name, value)
    block._route_fla_kernel = lambda: 1
    block._route_gdn_instance = lambda m: setattr(m, "_unsloth_gdn_routed", True)
    block._gdn_routed = lambda m: True

    heads, dim = 8, 128
    width = heads * dim

    class Mixer(torch.nn.Module):
        num_v_heads = num_k_heads = heads
        head_k_dim = head_v_dim = dim

    def body(kernel, x, g, beta, cu_seqlens):
        q, k, v = x.split(width, dim = -1)
        q, k, v = (t.unflatten(-1, (heads, dim)).contiguous() for t in (q, k, v))
        y, _ = kernel(q, k, v, g = g, beta = beta, use_qk_l2norm_in_kernel = True, cu_seqlens = cu_seqlens)
        return y

    class ToyDecoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_attn = Mixer()
            self.scan = block._gdn_chunk_adapter(chunk_gated_delta_rule)

        def forward(self, x, g, beta, cu_seqlens = None):
            return body(self.scan, x, g, beta, cu_seqlens)

    block._wrap(ToyDecoderLayer, {})
    layer = ToyDecoderLayer().train()
    gen = torch.Generator(device = "cuda").manual_seed(6)

    def inputs(batch, length, dtype):
        x = torch.randn(batch, length, 3 * width, device = "cuda", dtype = dtype, generator = gen)
        g = -0.1 * torch.rand(batch, length, heads, device = "cuda", generator = gen)
        beta = torch.rand(batch, length, heads, device = "cuda", dtype = dtype, generator = gen)
        return tuple(t.requires_grad_() for t in (x, g, beta))

    torch._dynamo.reset()
    cuts = torch.tensor([0, 21, 96, 256], device = "cuda", dtype = torch.int32)
    layer(*inputs(1, 256, torch.bfloat16), cu_seqlens = cuts).float().mean().backward()
    obs["warm_stats"] = dict(block._GDN_STATS)

    length = 1024
    shapes = {"dense": (2, None), "packed": (1, [0, 100, 600, 2 * length])}
    for dtype_name in ("float32", "bfloat16"):
        dtype = getattr(torch, dtype_name)
        for layout, (batch, cut) in shapes.items():
            n = length if cut is None else 2 * length
            cu = None if cut is None else torch.tensor(cut, device = "cuda", dtype = torch.int32)
            for capture in ("default", "fullgraph"):
                key = f"{dtype_name}/{layout}/{capture}"
                rec = obs["runs"][key] = {}
                torch._dynamo.reset()
                torch.cuda.empty_cache()
                compiled = torch.compile(layer, backend = "inductor", dynamic = True,
                                         fullgraph = capture == "fullgraph")
                try:
                    peaks, times = [], []
                    for rep in range(8):
                        args = inputs(batch, n, dtype)
                        dy = torch.randn(batch, n, heads, dim, device = "cuda", dtype = dtype, generator = gen)
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats()
                        before = torch.cuda.memory_allocated()
                        t0 = time.perf_counter()
                        y = compiled(*args, cu_seqlens = cu)
                        torch.autograd.backward(y, dy)
                        torch.cuda.synchronize()
                        times.append(time.perf_counter() - t0)
                        peaks.append(torch.cuda.max_memory_allocated() - before)
                        if rep == 0:
                            rec["finite"] = bool(torch.isfinite(y).all()) and all(
                                bool(torch.isfinite(t.grad).all()) for t in args)
                        del y, args, dy
                    rec["peak_mib_all"] = [round(p / 2**20, 3) for p in peaks]
                    rec["peak_mib"] = round(max(peaks[1:]) / 2**20, 3)
                    rec["step_ms_median"] = round(statistics.median(times[2:]) * 1e3, 3)
                except Exception as e:
                    rec["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    obs["stats"] = dict(block._GDN_STATS)
    for capture in ("default", "fullgraph"):
        try:
            obs[f"trace_{capture}"] = trace_peak(torch, layer, inputs, heads, dim, gen, capture)
        except Exception as e:
            obs[f"trace_{capture}"] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}


def trace_peak(torch, layer, inputs, heads, dim, gen, capture):
    torch._dynamo.reset()
    compiled = torch.compile(layer, backend = "inductor", dynamic = True, fullgraph = capture == "fullgraph")
    for _ in range(2):
        args = inputs(2, 1024, torch.float32)
        compiled(*args).backward(torch.randn(2, 1024, heads, dim, device = "cuda", generator = gen))
    args = inputs(2, 1024, torch.float32)
    dy = torch.randn(2, 1024, heads, dim, device = "cuda", generator = gen)
    torch.cuda.synchronize()
    torch.cuda.memory._record_memory_history(max_entries = 200000)
    y = compiled(*args)
    torch.autograd.backward(y, dy)
    torch.cuda.synchronize()
    snap = torch.cuda.memory._snapshot()
    torch.cuda.memory._record_memory_history(enabled = None)
    events = [e for dev in snap.get("device_traces", []) for e in dev]
    alive, total, best, best_set, best_i = {}, 0, -1, {}, -1
    timeline = []
    for i, e in enumerate(events):
        act = e.get("action")
        if act == "alloc":
            alive[e["addr"]] = e
            total += e["size"]
        elif act in ("free_requested",) and e["addr"] in alive:
            total -= alive.pop(e["addr"])["size"]
        timeline.append(total)
        if total > best:
            best, best_set, best_i = total, dict(alive), i

    def where(e):
        frames = [f for f in e.get("frames", []) if f.get("filename", "").endswith(".py")
                  and "/torch/" not in f["filename"]]
        return " <- ".join(f"{f['filename'].rsplit('/', 1)[-1]}:{f['line']}:{f['name']}" for f in frames[:5])

    rows = sorted(((e["size"], where(e)) for e in best_set.values()), reverse = True)
    return {"peak_mib_rel": round(best / 2**20, 3), "peak_event": best_i, "n_events": len(events),
            "alive_at_peak": [[round(sz / 2**20, 4), w] for sz, w in rows[:60]],
            "next_events": [[e.get("action"), round(e.get("size", 0) / 2**20, 4), where(e)]
                            for e in events[max(0, best_i - 6):best_i + 6]]}


if __name__ == "__main__":
    main()
