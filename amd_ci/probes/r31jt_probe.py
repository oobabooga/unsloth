#!/usr/bin/env python3
"""FLUX.1 dev Q4_K_M at 1536x1536 in plain diffusers, 20 steps, guidance 3.5, the start noise the native engine draws for a seed. ARM = variant:prompt:seed. Variants: text length 512 or 256 tokens, fixed or size-dependent shift. Keeps the last latent, the first denoiser output and the text vectors."""
import argparse, json, os, sys, time, traceback
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "512f:42"); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); r = {"state": a.state, "runs": []}; T0 = time.time()
save = lambda: out.write_text(json.dumps(r, indent = 1))
import numpy as np
def philox(seed, n):
    """The engine's start noise (its copy of torch's GPU generator): n float32 numbers."""
    M0, M1 = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57); c = [np.zeros(n, np.uint32) for _ in range(4)]; c[2] = np.arange(n, dtype = np.uint32); k0, k1 = seed & 0xFFFFFFFF, seed >> 32
    for _ in range(10):
        v1, v2 = c[0].astype(np.uint64) * M0, c[2].astype(np.uint64) * M1; hi = lambda v: (v >> np.uint64(32)).astype(np.uint32); lo = lambda v: v.astype(np.uint32)
        c = [hi(v2) ^ c[1] ^ np.uint32(k0), lo(v2), hi(v1) ^ c[3] ^ np.uint32(k1), lo(v1)]; k0, k1 = (k0 + 0x9E3779B9) & 0xFFFFFFFF, (k1 + 0xBB67AE85) & 0xFFFFFFFF
    i, p = np.float32(2.3283064e-10), np.float32(np.float32(2.3283064e-10) * np.float32(6.2831855)); u, v = c[0].astype(np.float32) * i + i / np.float32(2), c[1].astype(np.float32) * p + p / np.float32(2)
    return (np.sqrt(np.float32(-2) * np.log(u)) * np.sin(v)).astype(np.float32)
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
        ASKS = {1: "A cozy living room with a green sofa and a tall window, evening light, photo.", 2: "A red vintage bicycle leaning on a brick wall, morning sun, photo.", 4: "A bowl of oranges on a blue tablecloth, window light, photo."}
        q = torch.randn((1, 16, 192, 192), generator = torch.Generator("cuda").manual_seed(42), device = "cuda").flatten().cpu().numpy(); e = philox(42, q.size); r["noise_same_as_engine"] = [float(np.abs(q - e).max()), float((np.abs(q - e) < 1e-4).mean())]; r["noise_cuda"] = [float(x) for x in q[:4]]; print(r["noise_same_as_engine"], flush = True); save()
        for arm in a.arms.split(","):
            v, w, seed = arm.split(":"); ASK = ASKS[int(w)]; steps = []; x = {"arm": arm}; r["runs"].append(x); first.clear(); exact.update(on = "e" in v, i = 0); s = time.time()
            try:
                pipe.scheduler = type(pipe.scheduler).from_config(shipped, **({} if "d" in v else {"shift": float(np.exp(1.15)), "use_dynamic_shifting": False}))
                z = pipe(ASK, width = 1536, height = 1536, num_inference_steps = 20, guidance_scale = 3.5, max_sequence_length = int(v[:3]), latents = pipe._pack_latents(torch.from_numpy(philox(int(seed), 16 * 192 * 192)).reshape(1, 16, 192, 192), 1, 16, 192, 192).to("cuda", torch.bfloat16), callback_on_step_end = lambda _p, i, _t, k: (steps.append(k["latents"].float().cpu().numpy().astype(np.float16)), k)[1], output_type = "latent").images
                n = arm.replace(":", "_"); np.savez_compressed(out.with_name(f"lat_{n}.npz"), z = z.float().cpu().numpy().astype(np.float32), first = first["out"].astype(np.float16), **({"steps": np.stack(steps)} if arm == "256f:2:42" else {})); x.update(t = first["t"], g = first["g"], txt = first["txt"], sigmas = [round(float(q), 5) for q in pipe.scheduler.sigmas])
                l = pipe._unpack_latents(z, 1536, 1536, pipe.vae_scale_factor) / pipe.vae.config.scaling_factor + pipe.vae.config.shift_factor
                with torch.no_grad(): im = pipe.vae.decode(l.to(pipe.vae.dtype), return_dict = False)[0]
                pipe.image_processor.postprocess(im, output_type = "pil")[0].save(out.with_name(f"D{n}.png"))
            except Exception: x["error"] = traceback.format_exc()[-1500:]
            x["s"] = round(time.time() - s, 1); print(json.dumps(x)[:700], flush = True); save()
        with torch.no_grad(): e, q, _ = pipe.encode_prompt(ASKS[2], ASKS[2], max_sequence_length = 512); np.savez_compressed(out.with_name("text.npz"), t5 = e.float().cpu().numpy().astype(np.float16), pooled = q.float().cpu().numpy())
except Exception: r["error"] = traceback.format_exc()[-2500:]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], str(r.get("error"))[-600:])
