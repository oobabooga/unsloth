"""Decode only: four pictures of one request in one VAE call against one picture per call, on a shared-memory AMD PC. Which is closer to a float32 decode, and what do they cost?
Real VAE weights, set up by Studio's own apply_speed_optims; arms batch, one, one, batch per round. "one" is the change with no setting, "batch" is UNSLOTH_DIFFUSION_VAE_ROW_DECODE=batch; both go through Studio's own decode wrapper.
usage: row_decode.py CHECKOUT OUT.json [--tiny]
Every decode proves its route by the number of separate calls (4 or none), else VOID. Rule fixed before the run: one per call is as accurate as the batch when its mean error to float32 is at most 1.02x the batch's on every model and shape."""
import json, os, statistics as st, sys, time, traceback, types
from pathlib import Path
C, OUT, TINY = sys.argv[1], Path(sys.argv[2]), "--tiny" in sys.argv; H = Path(__file__).resolve().parent; sys.path.insert(0, C + "/studio/backend")
import logging; logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="LOG %(message)s"); log = logging.getLogger("rowdec"); logging.getLogger("httpx").setLevel(logging.WARNING)
import diffusers, numpy as np, torch
from PIL import Image
from core.inference import diffusion_speed as SP
from core.inference import diffusion_vae_oom as OOM, diffusion_vae_rows as ROWS
from core.inference.diffusion_families import detect_family
dev = "cpu" if TINY else "cuda"; q = None if TINY else torch.cuda; ROUNDS = 2 if TINY else 5
if TINY: target = types.SimpleNamespace(backend="cpu", device="cpu", dtype=torch.bfloat16)
else:
    from core.inference.diffusion_device import resolve_diffusion_device_target
    target = resolve_diffusion_device_target()
print("ROWDEC_ENV", torch.__version__, torch.version.hip, target, flush=True)
if TINY: ROWS._one_per_call = lambda vae, z: os.environ.get(ROWS.ROW_DECODE_ENV) != "batch"
MODELS = [("Z-Image-Turbo", "unsloth/Z-Image-Turbo", "AutoencoderKL"), ("Krea-2", "unsloth/Krea-2-Turbo", "AutoencoderKLQwenImage"), ("MOSS-Image", "OpenMOSS-Team/MOSS-Image-SFT", "AutoencoderKLFlux2"), ("Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo", "AutoencoderKLQwenImage21")]
TK = {"AutoencoderKL": dict(block_out_channels=(32, 64), down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, latent_channels=4, sample_size=64),
      "AutoencoderKLQwenImage": dict(base_dim=8, z_dim=4, dim_mult=[1, 2], num_res_blocks=1, temperal_downsample=[False], latents_mean=[0.] * 4, latents_std=[1.] * 4),
      "AutoencoderKLFlux2": dict(block_out_channels=(32, 64), down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, latent_channels=4)}
def load(repo, cls, dt):
    K = getattr(diffusers, cls)
    if TINY: torch.manual_seed(0); return K(**TK[cls]).to(dt).eval()
    return K.from_pretrained(repo, subfolder="vae", torch_dtype=dt).eval()
res = []; bad = 0
for label, repo, cls in MODELS:
    if TINY and cls not in TK: continue
    try:
        vae = load(repo, cls, target.dtype); pipe = types.SimpleNamespace(vae=vae, transformer=None)
        ap = SP.apply_speed_optims(pipe, target, is_gguf=False, family=detect_family(repo), speed_mode="default", logger=log); vae.to(dev); assert OOM.install(vae, log), "Studio's decode wrapper was not installed"; print("ROWDEC_SETUP", label, cls, next(vae.decoder.parameters()).dtype, json.dumps({k: v for k, v in ap.items() if v}, default=str)[:600], flush=True)
        full = load(repo, cls, torch.float32)        # stock float32 decoder: the reference
        for shape in ((64, 64),) if TINY else ((1024, 1024), (512, 512), (832, 1216)):
            w, h = shape; X = []
            for i in range(4):
                im = Image.open(H / f"p{i}.jpg"); r = max(w / im.width, h / im.height); im = im.resize((round(im.width * r + .5), round(im.height * r + .5)), Image.LANCZOS).crop((0, 0, w, h)); X.append(torch.from_numpy(np.array(im)).permute(2, 0, 1))
            x = torch.stack(X).float() / 127.5 - 1; ch = getattr(full.config, "input_channels", None) or getattr(full.config, "in_channels", 3)
            if ch == 4: x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
            if "QwenImage" in cls: x = x[:, :, None]
            full.to(dev)
            with torch.no_grad():
                z = torch.cat([full.encode(x[i:i + 1].to(dev)).latent_dist.mode() for i in range(4)]); ref = torch.cat([full.decode(z[i:i + 1], return_dict=False)[0].float().cpu() for i in range(4)])
            full.to("cpu"); z = z.to(target.dtype)
            if q: q.empty_cache()
            def go(a):
                os.environ.pop(ROWS.ROW_DECODE_ENV, None)
                if a == "batch": os.environ[ROWS.ROW_DECODE_ENV] = "batch"
                c = dict(vae.__dict__.get(ROWS.STATS_ATTR) or {}).get("chunks", 0); y = vae.decode(z, return_dict=False)[0]; c = dict(vae.__dict__.get(ROWS.STATS_ATTR) or {}).get("chunks", 0) - c
                assert c == (4 if a == "one" else 0), f"VOID: {a} made {c} separate calls"; return y
            R = {a: {"ms": [], "peak_mib": 0, "same_every_time": True} for a in ("batch", "one")}; first = {}
            for n in range(-1, ROUNDS):
                for a in ("batch", "one", "one", "batch"):
                    if q: q.synchronize(); q.empty_cache(); q.reset_peak_memory_stats(); b = q.memory_reserved()
                    t = time.perf_counter()
                    with torch.no_grad(): y = go(a)
                    if q: q.synchronize()
                    ms = (time.perf_counter() - t) * 1000
                    if n >= 0: R[a]["ms"].append(round(ms, 1))
                    if q: R[a]["peak_mib"] = max(R[a]["peak_mib"], (q.max_memory_reserved() - b) >> 20)
                    y = y.float().cpu()
                    if a in first: R[a]["same_every_time"] &= bool(torch.equal(y, first[a]))
                    else: first[a] = y
                    del y
            px = lambda t: (t.clamp(-1, 1) / 2 + .5) * 255
            for a in R:
                d = (px(first[a]) - px(ref)).abs(); R[a].update(median_ms=round(st.median(R[a]["ms"]), 1), err_mean=round(float(d.mean()), 5), err_max=round(float(d.max()), 2), err_per_picture=[round(float(v), 5) for v in d.flatten(1).mean(1)], psnr=round(float(10 * torch.log10(255**2 / ((px(first[a]) - px(ref))**2).mean().clamp_min(1e-12))), 2), finite=bool(torch.isfinite(first[a]).all()))
            d = (px(first["one"]).round() - px(first["batch"]).round()).abs(); slow = round(100 * (R["one"]["median_ms"] / R["batch"]["median_ms"] - 1), 1); aa = round(100 * (max(R["batch"]["ms"]) / min(R["batch"]["ms"]) - 1), 1); ok = R["one"]["err_mean"] <= 1.02 * R["batch"]["err_mean"] + 1e-6
            r = {"model": label, "shape": f"{w}x{h}", "arms": R, "one_vs_batch": {"mean": round(float(d.mean()), 5), "max": int(d.max())}, "as_accurate": ok, "slower_pct": slow, "batch_spread_pct": aa}; res.append(r); OUT.write_text(json.dumps(res, indent=1))
            print("ROWDEC", label, r["shape"], *(f"| {a}: {v['median_ms']} ms, peak {v['peak_mib']} MiB, error to float32 mean {v['err_mean']} max {v['err_max']} PSNR {v['psnr']}, repeats {v['same_every_time']}" for a, v in R.items()), "| one against batch", r["one_vs_batch"], f"| one is {slow} % slower (batch spread {aa} %)", "| AS ACCURATE" if ok else "| WORSE", flush=True)
        del vae, full, pipe
        if q: q.empty_cache()
    except Exception: bad += 1; print("ROWDEC_ERROR", label, traceback.format_exc()[-1800:], flush=True)  # noqa: E701
print("ROWDEC_DONE", len(res), "cells", bad, "errors; as accurate everywhere:", bool(res) and all(r["as_accurate"] for r in res), flush=True); sys.exit(1 if bad else 0)
