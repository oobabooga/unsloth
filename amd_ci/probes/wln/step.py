#!/usr/bin/env python3
"""One Wan2.2-TI2V-5B arm per process (public repo, no token). Arms:
  prep   download the transformer once (shared HF_HOME)
  micro  head tree only: one real-dims WanTransformerBlock (random weights, bf16) stock vs forced fused vs the module's
         own self-check verdict; max diff + per-block time
  studio --backend <tree>: install the tree's video_wan_fused.install_for_pipe (the call Studio's video patch makes),
         then denoise steps (transformer forward, per-token timestep as WanPipeline's expand_timesteps) at each shape
  fp32   stock fp32 forward, reference for the parity check
Saves the step output per shape as <work>/<tag>_<shape>.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
import traceback
from pathlib import Path

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
# (frames, height, width) of the video -> latent (1 + (f-1)/4, h/16, w/16), 48 channels
SHAPES = {"s480": (81, 480, 832), "s704": (121, 704, 1280)}


def latent_shape(f, h, w):
    return (1, 48, 1 + (f - 1) // 4, h // 16, w // 16)


def inputs(shape, device, dtype):
    import torch
    g = torch.Generator().manual_seed(1234)
    lat = torch.randn(latent_shape(*SHAPES[shape]), generator = g)
    enc = torch.randn(1, 512, 4096, generator = g) * 0.2
    _, _, F, H, W = lat.shape
    seq = F * (H // 2) * (W // 2)
    ts = torch.full((1, seq), 700.0)
    return lat.to(device, dtype), enc.to(device, dtype), ts.to(device)


def sync():
    import torch
    torch.cuda.synchronize()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required = True, choices = ("prep", "prep_full", "micro", "studio", "fp32"))
    ap.add_argument("--backend", required = True)
    ap.add_argument("--work", required = True)
    ap.add_argument("--out", required = True)
    ap.add_argument("--tag", default = "")
    ap.add_argument("--shapes", default = "s480,s704")
    ap.add_argument("--reps", type = int, default = 3)
    a = ap.parse_args()
    sys.path.insert(0, a.backend)
    res: dict = {"arm": a.arm, "tag": a.tag}
    out, work = Path(a.out), Path(a.work)
    work.mkdir(parents = True, exist_ok = True)

    def save():
        out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")
    try:
        import torch
        import diffusers
        res["env"] = {"torch": torch.__version__, "hip": torch.version.hip, "diffusers": diffusers.__version__,
                      "arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None)}
        try:
            import triton
            res["env"]["triton"] = triton.__version__
        except Exception as exc:  # noqa: BLE001
            res["env"]["triton"] = repr(exc)
        if a.arm in ("prep", "prep_full"):
            from huggingface_hub import snapshot_download
            t = time.time()
            p = snapshot_download(REPO, allow_patterns = ["transformer/*"] if a.arm == "prep" else None, token = False)
            res["prep_s"] = round(time.time() - t, 1)
            res["path"] = p
            save()
            return 0
        from core.inference import video_wan_fused as wf
        res["studio_file"] = wf.__file__
        if a.arm == "micro":
            return micro(a, res, save, wf)
        from diffusers import WanTransformer3DModel
        dtype = torch.float32 if a.arm == "fp32" else torch.bfloat16
        if a.arm == "studio":
            import types
            # before load, as in Studio (video.py installs the patches right after the pipe is built, pre-offload)
            res["install"] = wf.install_for_pipe(types.SimpleNamespace(
                transformer = WanTransformer3DModel.__new__(WanTransformer3DModel)), dtype, "cuda:0")
        t = time.time()
        model = WanTransformer3DModel.from_pretrained(REPO, subfolder = "transformer", torch_dtype = dtype,
                                                      token = False).to("cuda").eval()
        res["load_s"] = round(time.time() - t, 1)
        save()
        res["shapes"] = {}
        for shape in a.shapes.split(","):
            r = res["shapes"].setdefault(shape, {})
            try:
                lat, enc, ts = inputs(shape, "cuda", dtype)
                r["tokens"] = ts.shape[1]
                c0 = dict(wf.counts())
                times = []
                with torch.inference_mode():
                    for i in range(1 + (a.reps if a.arm == "studio" else 0)):
                        torch.cuda.reset_peak_memory_stats()
                        sync()
                        t = time.perf_counter()
                        y = model(hidden_states = lat, timestep = ts, encoder_hidden_states = enc,
                                  return_dict = False)[0]
                        sync()
                        dt = (time.perf_counter() - t) * 1000
                        if i == 0:
                            r["first_ms"] = round(dt, 1)
                            torch.save(y.float().cpu(), work / f"{a.tag}_{shape}.pt")
                        else:
                            times.append(dt)
                r["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                if times:
                    r["times_ms"] = [round(x, 1) for x in times]
                    r["med_ms"] = round(st.median(times), 1)
                c1 = dict(wf.counts())
                r["counts"] = {k: c1.get(k, 0) - c0.get(k, 0) for k in c1}
                r["finite"] = bool(torch.isfinite(y).all())
                del y, lat, enc, ts
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                r["error"] = traceback.format_exc()[-3000:]
            save()
        res["installed"] = wf.is_installed()
        res["verified"] = {str(k): v for k, v in getattr(wf, "_VERIFIED", {}).items()}
    except Exception:  # noqa: BLE001
        res["error"] = traceback.format_exc()[-4000:]
    save()
    return 0


def micro(a, res, save, wf):
    """Real TI2V-5B block dims, random weights: forced fused (wf._fused_forward) vs stock, plus wf._verify."""
    import torch
    from diffusers.models.transformers.transformer_wan import WanTransformerBlock, WanRotaryPosEmbed
    torch.manual_seed(0)
    blk = WanTransformerBlock(3072, 14336, 24, "rms_norm_across_heads", True, 1e-6, None).to("cuda", torch.bfloat16).eval()
    with torch.no_grad():
        blk.scale_shift_table.data = torch.randn_like(blk.scale_shift_table.float()) / 3072 ** 0.5
        for n, p in blk.named_parameters():
            if "norm2" in n:
                p.data = (1 + 0.1 * torch.randn_like(p.float())) if n.endswith("weight") else 0.1 * torch.randn_like(p.float())
    res["table_dtype"] = str(blk.scale_shift_table.dtype)
    res["install"] = wf.install(torch.bfloat16, "cuda:0")
    if not res["install"]:
        # base tree / gate refused: still measure the kernels themselves
        import importlib
        mod = importlib.import_module(wf._MODULE)
        wf._STATE["module"] = mod
        if wf._attn_supported(mod.WanAttnProcessor):
            wf._STATE["attn_call"] = mod.WanAttnProcessor.__call__
    res["attn_fused"] = wf._STATE.get("attn_call") is not None
    res["kernels"] = wf._kernels() is not None
    res["shapes"] = {}
    for shape in a.shapes.split(","):
        r = res["shapes"].setdefault(shape, {})
        try:
            f, h, w = SHAPES[shape]
            F, H, W = 1 + (f - 1) // 4, h // 32, w // 32
            L = F * H * W
            x = torch.randn(1, L, 3072, device = "cuda", dtype = torch.bfloat16)
            enc = torch.randn(1, 512, 3072, device = "cuda", dtype = torch.bfloat16)
            temb = (torch.randn(1, L, 6, 3072, device = "cuda") * 0.3).to(torch.bfloat16)
            rope = WanRotaryPosEmbed(128, (1, 2, 2), 1024).cuda()
            rot = rope(torch.empty(1, 48, F, H * 2, W * 2, device = "cuda"))
            stock = WanTransformerBlock.forward
            stock = getattr(stock, "__wrapped__", stock)
            with torch.no_grad():
                ref = stock(blk, x, enc, temb, rot)
                got = wf._fused_forward(blk, x, enc, temb, rot)
                ref32 = None
                r["bit_equal"] = bool(torch.equal(ref, got))
                d = (ref.float() - got.float()).abs()
                r["max_diff"] = d.max().item()
                r["n_diff"] = int((d > 0).sum().item())
                r["numel"] = d.numel()
                r["max_ref"] = ref.float().abs().max().item()
                r["verify"] = wf._verify(blk, (x, enc, temb, rot), stock)
                # per-kernel bit check (stats + modnorm vs the stock norm1 chain)
                table = blk.scale_shift_table
                mean, rstd = wf._stats(x, 1e-6)
                k = wf._kernels()
                n_f = k["modnorm"](x, mean, rstd, temb, table, 0, 1)
                sh, sc = (table.unsqueeze(0) + temb.float()).chunk(6, dim = 2)[:2]
                n_s = (blk.norm1(x.float()) * (1 + sc.squeeze(2)) + sh.squeeze(2)).type_as(x)
                r["modnorm_bit_equal"] = bool(torch.equal(n_f, n_s))
                ln_f = torch.nn.functional.layer_norm(x.float(), (3072,), eps = 1e-6)
                r["stats_bit_equal"] = bool(torch.equal(((x.float() - mean.view(1, L, 1)) * rstd.view(1, L, 1)), ln_f))
                a_f = k["affine_norm"](x, mean, rstd, blk.norm2.weight, blk.norm2.bias)
                r["affine_bit_equal"] = bool(torch.equal(a_f, blk.norm2(x.float()).type_as(x)))
                for name, fn in (("stock", lambda: stock(blk, x, enc, temb, rot)),
                                 ("fused", lambda: wf._fused_forward(blk, x, enc, temb, rot))):
                    for _ in range(2):
                        fn()
                    ts = []
                    for _ in range(7):
                        sync()
                        t = time.perf_counter()
                        fn()
                        sync()
                        ts.append((time.perf_counter() - t) * 1000)
                    r[f"{name}_ms"] = round(st.median(ts), 3)
                    r[f"{name}_ms_all"] = [round(v, 2) for v in ts]
                r["speedup"] = round(r["stock_ms"] / r["fused_ms"], 4)
            del x, enc, temb, ref, got
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            r["error"] = traceback.format_exc()[-3000:]
        save()
    save()
    return 0


if __name__ == "__main__":
    sys.exit(main())
