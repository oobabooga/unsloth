"""plain.py KEPT.pt OUTDIR JOBS: diffusers alone, no Studio. JOBS: decode (Studio's latents through the 32-bit decoder), q4 / q8 / bf16 = the same noise and prompt rows through the plain denoiser, then the 32-bit decoder."""
import json, sys, time
from pathlib import Path
import torch, numpy as np
from diffusers import AutoencoderKLWan, GGUFQuantizationConfig, WanPipeline, WanTransformer3DModel
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download
B = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"; G = "unsloth/Wan2.2-TI2V-5B-GGUF"; k = torch.load(sys.argv[1], map_location = "cpu"); O = Path(sys.argv[2]); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 8; dev = "cuda"
vae = AutoencoderKLWan.from_pretrained(B, subfolder = "vae", torch_dtype = torch.float32).to(dev)


@torch.no_grad()
def show(z, name):
    t = time.time(); v = vae.decode(z.to(dev, torch.float32), return_dict = False)[0]; f = ((v[0].permute(1, 2, 3, 0).float().cpu().numpy() + 1) / 2).clip(0, 1); export_to_video(list(f), str(O / f"plain_{name}.mp4"), fps = 24, quality = 8); print("PLAIN", name, "decoded", round(time.time() - t, 1), "s", float(z.abs().max()), flush = True); del v; torch.cuda.empty_cache()


for job in sys.argv[3].split(","):
    try:
        if job == "decode": show(k["z"], "decode"); continue
        if job == "bf16": t = WanTransformer3DModel.from_pretrained(B, subfolder = "transformer", torch_dtype = torch.bfloat16)
        else: t = WanTransformer3DModel.from_single_file(hf_hub_download(G, f"Wan2.2-TI2V-5B-{dict(q4 = 'Q4_K_M', q8 = 'Q8_0')[job]}.gguf"), quantization_config = GGUFQuantizationConfig(compute_dtype = torch.bfloat16), config = B, subfolder = "transformer", torch_dtype = torch.bfloat16)
        p = WanPipeline.from_pretrained(B, transformer = t.to(dev), vae = vae, text_encoder = None, tokenizer = None); s = time.time()
        z = p(prompt_embeds = k["prompt"][0].to(dev, torch.bfloat16), negative_prompt_embeds = k["prompt"][1].to(dev, torch.bfloat16), latents = k["noise"].to(dev), width = 1280, height = 704, num_frames = 49, num_inference_steps = steps, guidance_scale = 5.0, output_type = "latent").frames
        m = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1); d = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1); z = z.float().cpu() * d + m
        torch.save(z, O / f"plain_{job}{steps}.pt"); print("PLAIN", job, steps, "steps", round(time.time() - s, 1), "s", p.scheduler.__class__.__name__, p.scheduler.config.get("flow_shift"), "against Studio's latents: mean", float((z - k["z"]).abs().mean()), flush = True)
        show(z, f"{job}{steps}"); del p, t; torch.cuda.empty_cache()
    except Exception as e: print("PLAIN ERROR", job, repr(e)[:700], flush = True)
