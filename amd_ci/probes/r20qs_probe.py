#!/usr/bin/env python3
"""LoRA layers beside packed GGUF layers while Studio streams the blocks from RAM: a small stack of real GGUFLinear blocks (Q8_0, 1.1 GB) on the real card, streamed output against resident output, bit for bit."""
import argparse, json, logging, sys, types
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
r = {"state": a.state, "cells": []}; be = Path(a.checkout).resolve() / "studio/backend"; sys.path.insert(0, str(be)); logging.basicConfig(level = logging.INFO)
try:
    import torch, gguf
    r["gpu"] = torch.cuda.get_device_name(0)
    if (be / "core/inference/video_gguf_lora.py").exists():
        from diffusers.quantizers.gguf.utils import GGUFLinear, GGUFParameter
        from core.inference import diffusion_memory as dm, video_gguf_lora as g
        from core.inference.diffusion_lora_addmm import _hooked
        T, D, N = gguf.GGMLQuantizationType.Q8_0, 2048, 16

        class Block(torch.nn.Module):
            def __init__(self, i):
                super().__init__(); rng = torch.Generator().manual_seed(i); self.norm = torch.nn.LayerNorm(D, dtype = torch.bfloat16)
                for n, (x, y) in {"to_q": (D, D), "to_v": (D, D), "up": (D, 4 * D), "down": (4 * D, D)}.items():
                    l = GGUFLinear(x, y, bias = False, compute_dtype = torch.bfloat16); w = (torch.randn(y, x, generator = rng) / x ** .5).numpy()
                    l.weight = GGUFParameter(torch.from_numpy(gguf.quants.quantize(w, T).copy()), requires_grad = False, quant_type = T); self.add_module(n, l)
            def forward(self, x):
                h = self.norm(x); h = self.to_q(h) + self.to_v(h); x = x + h; return x + self.down(torch.nn.functional.gelu(self.up(self.norm(x)), approximate = "tanh"))

        class Stack(torch.nn.Module):
            _no_split_modules = ["Block"]; dtype = torch.bfloat16
            def __init__(self): super().__init__(); self.transformer_blocks = torch.nn.ModuleList(Block(i) for i in range(N))
            def forward(self, x):
                for b in self.transformer_blocks: x = b(x)
                return x
        def deltas(m, rank):
            rng = torch.Generator().manual_seed(7); return {n: [(torch.randn(rank, l.in_features, generator = rng) / 45, torch.randn(l.out_features, rank, generator = rng) / 90, .8)] for n, l in m.named_modules() if isinstance(l, GGUFLinear)}
        x = torch.randn(1, 3000, D, generator = torch.Generator().manual_seed(1)).to("cuda", torch.bfloat16)
        def run(m):
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); before = torch.cuda.memory_allocated()
            with torch.inference_mode(): out = [m(x).cpu() for _ in range(3)]
            return out, round((torch.cuda.max_memory_allocated() - before) / 1e6)
        def lora(rank):
            m = Stack(); d = deltas(m, rank); g.check(m, d, "stack"); g.attach_(m, d); return m
        base, _ = run(Stack().to("cuda"))
        for rank in (32, 450):
            m = lora(rank).to("cuda"); held = torch.cuda.memory_allocated(); want, _ = run(m); del m; torch.cuda.empty_cache()
            for how in ("studio_blocks", "studio_part_resident", "leaf"):
                m = lora(rank); c = {"rank": rank, "how": how}; r["cells"].append(c)
                if how == "leaf":
                    from diffusers.hooks import apply_group_offloading
                    apply_group_offloading(m, onload_device = torch.device("cuda"), offload_device = torch.device("cpu"), offload_type = "leaf_level", use_stream = True)
                else:
                    pipe = types.SimpleNamespace(transformer = m, components = {"transformer": m}); c["applied"] = bool(dm._apply_group_offload(pipe, "cuda", logging.getLogger("x"), **({"resident_transformer_mib": 400} if "part" in how else {})))
                got, peak = run(m); L = m.transformer_blocks[0].to_q
                c.update(equal = all(torch.equal(u, v) for u, v in zip(want, got)), lora_changes = not torch.equal(want[0], base[0]), peak_mb = peak, resident_mb = round(held / 1e6), factor_hooked = _hooked(next(iter(L.lora_A.values()))), max_diff = max(float((u.float() - v.float()).abs().max()) for u, v in zip(want, got))); print(c, flush = True)
                del m, got; torch.cuda.empty_cache()
except Exception as e:
    import traceback; r["error"] = traceback.format_exc()[-1500:]; print(r["error"])
Path(a.out).write_text(json.dumps(r, indent = 1))
