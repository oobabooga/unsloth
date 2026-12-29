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
    top = {"V": 0.0, "M": 0.0, "calls": 0, "bad": 0}; watch = [False]
    class Spy:
        def __init__(self, kernel, name): self.kernel, self.name = kernel, name
        def __getattr__(self, k): return getattr(self.kernel, k)
        def __getitem__(self, grid):
            run = self.kernel[grid]
            def go(t, *x, **k):
                if watch[0]:  # both kernels take the stored tensor first
                    f = t.float(); top["bad"] += int((~torch.isfinite(f)).sum()) if self.name == "M" else 0; top[self.name] = max(top[self.name], float(f.abs().max())); top["calls"] += self.name == "M"
                return run(t, *x, **k)
            return go
    L._winograd_hw_f4x3_batched_gemm_kernel = Spy(L._winograd_hw_f4x3_batched_gemm_kernel, "V"); L._winograd_hw_f4x3_output_transform_kernel = Spy(L._winograd_hw_f4x3_output_transform_kernel, "M")
    def arm(name, fn, ref, wino):
        C.ALLOW_WINOGRAD = wino; fn(); T.reset_counts(); torch.cuda.synchronize(); t = time.time(); fn(); torch.cuda.synchronize(); s = time.time() - t
        top.update(V = 0.0, M = 0.0, calls = 0, bad = 0); watch[0] = True; y = fn().float(); watch[0] = False
        e = (y - ref).double(); r = {"what": name, "wino": wino, "s": round(s, 2), "finite": bool(torch.isfinite(y).all()), "rel_l2": float(e.norm() / ref.double().norm()), "worst": float(e.abs().max()), "ref_max": float(ref.abs().max()), "max_V": round(top["V"], 1), "max_M": round(top["M"], 1), "not_finite_M": top["bad"], "calls": top["calls"], "counts": dict(T.COUNTS)}
        R["rows"].append(r); print(json.dumps(r), flush = True); save(); return y
    with torch.inference_mode():
        vae = AutoencoderKLWan.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", subfolder = "vae", torch_dtype = torch.float32).cuda().eval()
        z = torch.load(H / "latent.pt").cuda().float()[:, :, :5]; clip = vae.decode(z, return_dict = False)[0].clamp(-1, 1); print("clip", tuple(clip.shape), flush = True)
        vae.decoder.to(torch.bfloat16); vae.post_quant_conv.to(torch.bfloat16); print("wrapped", T.install(vae)); zb = z.bfloat16(); C.ALLOW_WINOGRAD = False
        for w in (False, True): arm("Wan decode, 17 frames", lambda: vae.decode(zb, return_dict = False)[0], clip, w)
        del vae; torch.cuda.empty_cache(); from_repo = dict(pretrained_model_name_or_path = "unsloth/LTX-2.5-FP8", subfolder = "vae"); x = clip[..., :704, :1280]
        f32 = AutoencoderKLLTX2Video.from_pretrained(**from_repo, torch_dtype = torch.float32).cuda().eval(); refs = {n: f32.encode(x[:, :, :n]).latent_dist.mode() for n in (1, 17)}; back = f32.decode(refs[17], return_dict = False)[0]; del f32; torch.cuda.empty_cache()
        vae = AutoencoderKLLTX2Video.from_pretrained(**from_repo, torch_dtype = torch.bfloat16).cuda().eval()
        for n in refs: arm(f"LTX-2.5 encode, {n} frame(s), before the kernels", lambda: vae.encode(x[:, :, :n].bfloat16()).latent_dist.mode(), refs[n], False)
        print("wrapped", T.install(vae))
        for n in refs:
            for w in (False, True): arm(f"LTX-2.5 encode, {n} frame(s)", lambda: vae.encode(x[:, :, :n].bfloat16()).latent_dist.mode(), refs[n], w)
        for w in (False, True): arm("LTX-2.5 decode, 17 frames", lambda: vae.decode(refs[17].bfloat16(), return_dict = False)[0], back, w)
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True); print("done", R["min"], flush = True)
