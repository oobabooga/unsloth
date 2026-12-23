"""Which one is wrong on the AMD card: Studio's bf16 image decode or a stock float32 decode? Both against a float32 decode of the same latent on the CPU, and against the original picture.
usage: vae_ref.py CHECKOUT OUT.json      Rule fixed before the run: a decode is BROKEN when its mean difference to the CPU's float32 is above 2 of 255 (bf16 on a CPU: 0.14 to 0.25)."""
import json, os, sys, time, traceback, types
from pathlib import Path
C, OUT = sys.argv[1], Path(sys.argv[2]); H = Path(__file__).resolve().parent; sys.path.insert(0, C + "/studio/backend")
import diffusers, numpy as np, torch
from PIL import Image
from core.inference import diffusion_speed as SP, diffusion_vae_oom as OOM
from core.inference.diffusion_families import detect_family
from core.inference.diffusion_device import resolve_diffusion_device_target
target = resolve_diffusion_device_target(); print("VAEREF_ENV", torch.__version__, torch.version.hip, sys.platform, target.dtype, flush=True); res = []; bad = 0
def load(repo, cls, dt): return getattr(diffusers, cls).from_pretrained(repo, subfolder="vae", torch_dtype=dt).eval()
px = lambda t: (t.float().cpu().reshape(3, *t.shape[-2:]).clamp(-1, 1) / 2 + .5) * 255
for label, repo, cls in (("Krea-2", "unsloth/Krea-2-Turbo", "AutoencoderKLQwenImage"), ("Z-Image-Turbo", "unsloth/Z-Image-Turbo", "AutoencoderKL"), ("MOSS-Image", "OpenMOSS-Team/MOSS-Image-SFT", "AutoencoderKLFlux2")):
    try:
        cpu = load(repo, cls, torch.float32); studio = load(repo, cls, target.dtype); pipe = types.SimpleNamespace(vae=studio, transformer=None); SP.apply_speed_optims(pipe, target, is_gguf=False, family=detect_family(repo), speed_mode="default", logger=None); studio.to("cuda"); OOM.install(studio, None)
        for w, h in ((512, 512), (832, 1216), (1024, 1024)):
            for i in (0, 3):
                im = Image.open(H / f"p{i}.jpg"); r = max(w / im.width, h / im.height); im = im.resize((round(im.width * r + .5), round(im.height * r + .5)), Image.LANCZOS).crop((0, 0, w, h)); x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 127.5 - 1; o = px(x); x = x[None]; x = x[:, :, None] if "QwenImage" in cls else x
                t = time.time(); D = lambda v, z: v.decode(z, return_dict=False)[0]
                with torch.no_grad():
                    z = cpu.encode(x).latent_dist.mode(); ref = px(D(cpu, z)); s = round(time.time() - t, 1); got = {}
                    got["studio_bf16"] = px(D(studio, z.to("cuda", target.dtype))); got["studio_bf16_again"] = px(D(studio, z.to("cuda", target.dtype)))
                    f = load(repo, cls, torch.float32).to("cuda"); got["stock_float32"] = px(D(f, z.to("cuda"))); got["stock_float32_again"] = px(D(f, z.to("cuda"))); ze = f.encode(x.to("cuda")).latent_dist.mode().cpu(); torch.backends.cudnn.enabled = False
                    try: got["stock_float32_no_miopen"] = px(D(f, z.to("cuda")))
                    except Exception as e: print("VAEREF_NOTE no_miopen", label, w, h, str(e)[:200], flush=True)
                    finally: torch.backends.cudnn.enabled = True
                    del f
                    b = load(repo, cls, target.dtype).to("cuda"); got["stock_bf16"] = px(D(b, z.to("cuda", target.dtype))); del b; torch.cuda.empty_cache()
                r = {"model": label, "shape": f"{w}x{h}", "picture": i, "cpu_s": s, "cpu_to_original": round(float((ref - o).abs().mean()), 3), "encoder_float32_rel": round(float((ze - z).abs().mean() / z.abs().mean()), 5), **{k: {"to_cpu": round(float((v - ref).abs().mean()), 3), "to_original": round(float((v - o).abs().mean()), 3)} for k, v in got.items()}}
                r["broken"] = [k for k in got if not r[k]["to_cpu"] <= 2]; res.append(r); OUT.write_text(json.dumps(res, indent=1)); print("VAEREF", json.dumps(r), flush=True)
                if r["broken"]:
                    for k in ("studio_bf16", "stock_float32"): Image.fromarray(got[k].round().byte().permute(1, 2, 0).numpy()).save(OUT.parent / f"vaeref_{label}_{w}x{h}_{i}_{k}.jpg", quality=92)
        del studio, pipe; torch.cuda.empty_cache()
    except Exception: bad += 1; print("VAEREF_ERROR", label, traceback.format_exc()[-1500:], flush=True)  # noqa: E701
n = {}
for r in res:
    for k in r["broken"]: n[k] = n.get(k, 0) + 1
print("VAEREF_DONE", len(res), "cells", bad, "errors; broken decodes:", n or "none", flush=True); sys.exit(1 if bad else 0)
