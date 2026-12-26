#!/usr/bin/env python3
"""FLUX.1 dev Q4_K_M at 1536x1536 in plain diffusers, 20 steps, guidance 3.5, the start noise of seed 42 or 1. Variants: text length 512 or 256 tokens, fixed or size-dependent shift. Keeps the last latent, the first denoiser output and the text vectors."""
import argparse, json, os, sys, time, traceback
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "512f:42"); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); r = {"state": a.state, "runs": []}; T0 = time.time()
save = lambda: out.write_text(json.dumps(r, indent = 1))
try:
    if a.state == "head":
        t = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "r31jt"; t.mkdir(exist_ok = True); os.environ.update(HF_HOME = str(t / "hf"), HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1")
        import numpy as np, torch
        from diffusers import FluxPipeline, FluxTransformer2DModel, GGUFQuantizationConfig
        from huggingface_hub import hf_hub_download
        def again(f):
            for i in range(6):
                try: return f()
                except Exception as e:
                    if i == 5: raise
                    print("again", repr(e)[:200], flush = True); time.sleep(60)
        gguf = again(lambda: hf_hub_download("unsloth/FLUX.1-dev-GGUF", "flux1-dev-Q4_K_M.gguf")); B = "unsloth/FLUX.1-dev"
        dit = again(lambda: FluxTransformer2DModel.from_single_file(gguf, quantization_config = GGUFQuantizationConfig(compute_dtype = torch.bfloat16), torch_dtype = torch.bfloat16, config = B, subfolder = "transformer"))
        pipe = again(lambda: FluxPipeline.from_pretrained(B, transformer = dit, torch_dtype = torch.bfloat16)).to("cuda"); r["load_s"] = round(time.time() - T0, 1); save(); pipe.set_progress_bar_config(disable = True)
        shipped = pipe.scheduler.config; first = {}; f0 = dit.forward
        def forward(*x, **k):
            o = f0(*x, **k)
            if "out" not in first: first.update(out = o[0].detach().float().cpu().numpy(), t = k["timestep"].tolist(), g = k["guidance"].tolist(), txt = tuple(k["encoder_hidden_states"].shape))
            return o
        dit.forward = forward
        exact = {"on": False, "i": 0}; e0 = dit.time_text_embed.forward
        def embed(t, g, pooled):  # e: the time and the guidance as 32-bit numbers, not rounded to 16 bits first
            if exact["on"]: t = pipe.scheduler.timesteps[exact["i"]].float().expand(t.shape[0]).to(t.device); g = torch.full_like(g, 3500.0, dtype = torch.float32); exact["i"] += 1
            else: r.setdefault("rounded", []).append([float(t[0]), float(g[0])])
            return e0(t, g, pooled)
        dit.time_text_embed.forward = embed
        ASK = "A red vintage bicycle leaning on a brick wall, morning sun, photo."
        for arm in a.arms.split(","):
            v, seed = arm.split(":"); x = {"arm": arm}; r["runs"].append(x); first.clear(); exact.update(on = "e" in v, i = 0); s = time.time()
            try:
                pipe.scheduler = type(pipe.scheduler).from_config(shipped, **({} if "d" in v else {"shift": float(np.exp(1.15)), "use_dynamic_shifting": False}))
                z = pipe(ASK, width = 1536, height = 1536, num_inference_steps = 20, guidance_scale = 3.5, max_sequence_length = int(v[:3]), generator = torch.Generator("cuda").manual_seed(int(seed)), output_type = "latent").images
                n = arm.replace(":", "_"); np.savez_compressed(out.with_name(f"lat_{n}.npz"), z = z.float().cpu().numpy().astype(np.float32), first = first["out"].astype(np.float16)); x.update(t = first["t"], g = first["g"], txt = first["txt"], sigmas = [round(float(q), 5) for q in pipe.scheduler.sigmas])
                l = pipe._unpack_latents(z, 1536, 1536, pipe.vae_scale_factor) / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
                with torch.no_grad(): im = pipe.vae.decode(l.to(pipe.vae.dtype), return_dict = False)[0]
                pipe.image_processor.postprocess(im, output_type = "pil")[0].save(out.with_name(f"D{n}.png"))
            except Exception: x["error"] = traceback.format_exc()[-1500:]
            x["s"] = round(time.time() - s, 1); print(json.dumps(x)[:700], flush = True); save()
        with torch.no_grad(): e, q, _ = pipe.encode_prompt(ASK, ASK, max_sequence_length = 512); np.savez_compressed(out.with_name("text.npz"), t5 = e.float().cpu().numpy().astype(np.float16), pooled = q.float().cpu().numpy())
except Exception: r["error"] = traceback.format_exc()[-2500:]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], str(r.get("error"))[-600:])
