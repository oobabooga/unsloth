#!/usr/bin/env python3
"""Small-model end to end of the Qwen-Image-2.1 eager step on one device (head_dim 128 so the kernel is eligible):
2 blocks, 2 heads, a 32x32-token target, 4 KV-cached steps, in --dtype. Three arms on the same weights and inputs:

  stock  no eager-tier patches, fast step only (what an explicit `off` load runs)
  tier   the eager tier's compile-safe patches + fast step (an eager-tier load today: the kernel never installs)
  head   the same + the fused step installed the way the head's load site does (wanted_on_load, install_for_pipe)

Reports qk_fused / mod_broadcast counts, bitwise equality and max abs diff head vs stock and head vs tier, and the
median wall time per render of each arm. JSON to --out.

  python cuda_e2e.py --root STUDIO_BACKEND --out e2e.json [--dtype float16] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import traceback
import types
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--dtype", default = "float16")
    ap.add_argument("--device", default = "cuda")
    ap.add_argument("--target", type = int, default = 32)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.root).resolve()))
    res: dict = {"dtype": a.dtype, "device": a.device}
    try:
        import torch
        import diffusers.models.transformers.transformer_qwenimage21 as qmod
        from core.inference import diffusion_eager_patches as ep
        from core.inference import diffusion_qwenimage21 as q
        from core.inference import diffusion_qwenimage21_eager as e

        dev = torch.device(a.device)
        dt = getattr(torch, a.dtype)
        res["torch"] = torch.__version__
        res["gpu"] = torch.cuda.get_device_name(0) if dev.type == "cuda" else None

        def model():
            torch.manual_seed(0)
            m = qmod.QwenImage21Transformer2DModel(
                num_layers = 2, attention_head_dim = 128, num_attention_heads = 2, context_in_dim = 24,
                in_channels = 8, out_channels = 8, axes_dims_rope = (16, 56, 56)).eval()
            with torch.no_grad():
                for p in m.parameters():
                    p.normal_(0, 0.05)
            return m.to(dev, dt)

        g = torch.Generator().manual_seed(7)
        text, th = 9, a.target
        vlm = torch.zeros(text, dtype = torch.bool)
        inp = {
            "encoder_hidden_states": torch.randn(1, text, 24, generator = g).to(dev, dt),
            "img_shapes": [[(1, th, th)]],
            "img_mask": torch.cat([vlm, torch.ones(th * th // 4, dtype = torch.bool)])[None].to(dev),
            "latents": torch.randn(1, th * th, 8, generator = g).to(dev, dt),
        }
        inp["encoder_hidden_states_mask"] = torch.ones(1, text, dtype = torch.long, device = dev)

        def render(m, steps = 4):
            outs = []
            kv = qmod.QwenImage21KVCache(len(m.transformer_blocks))
            lat = inp["latents"]
            with torch.inference_mode():
                for i in range(steps):
                    out = m(hidden_states = lat, timestep = torch.full((1,), 1.0 - i / steps, device = dev, dtype = dt),
                            encoder_hidden_states = inp["encoder_hidden_states"],
                            encoder_hidden_states_mask = inp["encoder_hidden_states_mask"],
                            img_shapes = inp["img_shapes"], img_mask = inp["img_mask"], kv_cache = kv,
                            kv_cache_mode = "extract" if i == 0 else "cached", return_dict = False)[0]
                    outs.append(out.clone())
                    lat = lat - 0.1 * out[:, -lat.shape[1]:]
            if dev.type == "cuda":
                torch.cuda.synchronize()
            return outs

        def timed(m, n = 7):
            render(m)
            ts = []
            for _ in range(n):
                t = time.perf_counter()
                render(m)
                ts.append((time.perf_counter() - t) * 1000)
            return round(statistics.median(ts), 3)

        q.install()
        ep.uninstall_patches()
        m_stock = model()
        stock = render(m_stock)
        res["stock_ms"] = timed(m_stock)
        res["applied_eager_patches"] = ep.install_compile_safe_patches()
        m_tier = model()
        tier = render(m_tier)
        res["tier_ms"] = timed(m_tier)
        target = types.SimpleNamespace(backend = "cuda", device = dev.type, ordinal = 0)
        res["wanted_eager_tier"] = e.wanted_on_load("eager", "eager", target, deferred = False)
        res["wanted_explicit_off"] = e.wanted_on_load("off", "off", target, deferred = False)
        res["why_unsupported"] = e.why_unsupported(qmod)
        m_head = model()
        res["installed"] = e.install_for_pipe(types.SimpleNamespace(transformer = m_head))
        s0 = dict(e.STATS)
        head = render(m_head)
        res["stats_one_render"] = {k: v - s0.get(k, 0) for k, v in e.STATS.items()}
        res["head_ms"] = timed(m_head)
        res["fusion"] = e._fusion(dev) if dev.type == "cuda" else None
        res["kernel_failed"] = bool(e._FAILED[0])

        def cmp(x, y):
            return {"equal": all(torch.equal(p, r) for p, r in zip(x, y)),
                    "max_abs": max(float((p.float() - r.float()).abs().max()) for p, r in zip(x, y)),
                    "mismatch_frac": statistics.mean(float((p != r).float().mean()) for p, r in zip(x, y))}

        res["head_vs_stock"] = cmp(head, stock)
        res["head_vs_tier"] = cmp(head, tier)
        res["tier_vs_stock"] = cmp(tier, stock)
        ep.uninstall_patches()
        res["verdict"] = "ok"
    except Exception as exc:  # noqa: BLE001
        res["verdict"] = "error"
        res["error"] = repr(exc)[:1000]
        res["traceback"] = traceback.format_exc()[-4000:]
    Path(a.out).write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")
    print("E2E", json.dumps({k: v for k, v in res.items() if k != "traceback"}, default = str), flush = True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
