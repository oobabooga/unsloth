#!/usr/bin/env python3
"""Wan 2.2 5B and LTX-2.5 video VAE on real pictures: Winograd on and off against 32 bit; the largest value the fp16 stores hold."""
import argparse, json, os, shutil, sys, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "x1w"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); R = {"state": a.state, "rows": []}; save = lambda: out.write_text(json.dumps(R, indent = 1)); save()
if a.state != "head": sys.exit(0)
W = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "x1w"; W.mkdir(parents = True, exist_ok = True)
for k in list(os.environ):
    if "TOKEN" in k or "API_KEY" in k: del os.environ[k]
import hubpin; os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HOME = str(W / "hf"), HF_HUB_CACHE = str(W / "hf/hub"), HF_XET_CACHE = str(W / "hf/xet"), HF_ASSETS_CACHE = str(W / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", MIOPEN_SEARCH_CUTOFF = "1", TRITON_CACHE_DIR = str(W / "triton"), UNSLOTH_DIFFUSION_ROCM_TRITON_CONV3D_PREBUILD = "0")
try:
    sys.path.insert(0, os.path.join(os.path.abspath(a.checkout), "studio", "backend"))
    import torch
    from diffusers import AutoencoderKLLTX2Video, AutoencoderKLWan
    from core.inference import diffusion_rocm_triton_conv3d as T
    from core.inference.rocm_triton_conv3d import _launch as L, conv3d as C
    top, now, watch = {}, [""], [False]
    class Zeros:  # what a kernel leaves unwritten then reads as 0, not as old memory
        def __getattr__(self, k): return torch.zeros if k == "empty" else getattr(torch, k)
    L.torch = Zeros()
    class Spy:
        def __init__(self, kernel, name): self.kernel, self.name = kernel, name
        def __getattr__(self, k): return getattr(self.kernel, k)
        def __getitem__(self, grid):
            run = self.kernel[grid]
            def go(t, *x, **k):
                if watch[0]:
                    f = t.float().abs(); q = top.setdefault(now[0], {"V": 0.0, "M": 0.0, "bad": 0}); q["bad"] += int((~torch.isfinite(f)).sum()); q[self.name] = max(q[self.name], float(f.nan_to_num(posinf = 1e9).max()))
                return run(t, *x, **k)
            return go
    L._winograd_hw_f4x3_batched_gemm_kernel = Spy(L._winograd_hw_f4x3_batched_gemm_kernel, "V"); L._winograd_hw_f4x3_output_transform_kernel = Spy(L._winograd_hw_f4x3_output_transform_kernel, "M")
    def named(vae):
        for n, m in vae.named_modules():
            f = getattr(m, "_conv_forward", None)
            if getattr(f, "_unsloth_triton_conv3d", False):
                def go(x, w, b, f = f, n = n): now[0] = n; return f(x, w, b)
                m._conv_forward = go
    def arm(name, fn, ref):
        C.ALLOW_WINOGRAD = True; top.clear(); watch[0] = True; y = fn().float(); watch[0] = False
        most = sorted(((round(q["M"], 1), round(q["V"], 1), q["bad"], n) for n, q in top.items()), reverse = True)
        r = {"what": name, "wino": True, "finite": bool(torch.isfinite(y).all()), "rel_l2": round(float((y - ref).double().norm() / ref.double().norm()), 5), "calls": len(top), "top_M": most[:4], "top_V": max((q[1] for q in most), default = 0), "not_finite": sum(q[2] for q in most)}
        R["rows"].append(r); print(json.dumps(r), flush = True); save()
    with torch.inference_mode():
        vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", subfolder = "vae", torch_dtype = torch.float32).cuda().eval()
        z = torch.load(H / "latent.pt").cuda().float()[:, :, :5]; clip = vae.decode(z, return_dict = False)[0].clamp(-1, 1)[..., :704, :1280]; g = torch.Generator().manual_seed(0); h, w = clip.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing = "ij"); still = lambda a: a.float()[None, None, None].expand(1, 3, 17, h, w).cuda().contiguous()
        low = torch.nn.functional.interpolate(torch.randn(1, 3, 5, h // 32, w // 32, generator = g), (17, h, w), mode = "trilinear").cuda()
        X = {"photo clip": clip, "white": still(torch.ones(h, w)), "black": still(-torch.ones(h, w)), "squares 8 px": still(((yy // 8 + xx // 8) % 2) * 2 - 1), "squares 64 px": still(((yy // 64 + xx // 64) % 2) * 2 - 1), "lines 1 px": still((xx % 2) * 2 - 1), "noise": (torch.rand(1, 3, 17, h, w, generator = g) * 2 - 1).cuda(), "noise black and white": torch.randn(1, 3, 17, h, w, generator = g).sign().cuda(), "colour clouds": low.mul(3).clamp(-1, 1), "cuts black to white": torch.cat([still(-torch.ones(h, w))[:, :, :9], still(torch.ones(h, w))[:, :, :8]], 2), "photo, contrast x4": clip.mul(4).clamp(-1, 1)}
        ZW = {n: vae.encode(x).latent_dist.mode() for n, x in X.items()}; RW = {n: vae.decode(q, return_dict = False)[0] for n, q in ZW.items()}
        vae.decoder.to(torch.bfloat16); vae.post_quant_conv.to(torch.bfloat16); print("wrapped", T.install(vae)); named(vae)
        for n, q in ZW.items(): arm("Wan decode: " + n, lambda: vae.decode(q.bfloat16(), return_dict = False)[0], RW[n])
        del vae, RW, ZW; torch.cuda.empty_cache(); from_repo = dict(pretrained_model_name_or_path = "unsloth/LTX-2.5-FP8", subfolder = "vae")
        f32 = AutoencoderKLLTX2Video.from_pretrained(**from_repo, torch_dtype = torch.float32).cuda().eval(); E = {n: f32.encode(x).latent_dist.mode() for n, x in X.items()}; E1 = {n: f32.encode(x[:, :, :1]).latent_dist.mode() for n, x in X.items()}; B = {n: f32.decode(q, return_dict = False)[0] for n, q in E.items()}; del f32; torch.cuda.empty_cache()
        vae = AutoencoderKLLTX2Video.from_pretrained(**from_repo, torch_dtype = torch.bfloat16).cuda().eval(); print("wrapped", T.install(vae)); named(vae)
        for n, x in X.items():
            arm("LTX-2.5 encode, 1 frame: " + n, lambda: vae.encode(x[:, :, :1].bfloat16()).latent_dist.mode(), E1[n]); arm("LTX-2.5 encode, 17 frames: " + n, lambda: vae.encode(x.bfloat16()).latent_dist.mode(), E[n]); arm("LTX-2.5 decode: " + n, lambda: vae.decode(E[n].bfloat16(), return_dict = False)[0], B[n])
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True); print("done", R["min"], flush = True)
