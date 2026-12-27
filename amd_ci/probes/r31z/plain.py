"""plain.py KEPT.pt OUTDIR JOB STEPS: diffusers alone, no Studio. JOB q4 / bf16: Studio's noise and prompt rows through the plain denoiser; the latents are saved, Studio's decoder shows them later."""
import sys, time
from pathlib import Path
import torch
from diffusers import AutoencoderKLWan, GGUFQuantizationConfig, WanPipeline, WanTransformer3DModel
from huggingface_hub import hf_hub_download
B = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"; k = torch.load(sys.argv[1], map_location = "cpu"); O = Path(sys.argv[2]); job, steps, shift = sys.argv[3], int(sys.argv[4]), float(sys.argv[5]); dev = "cuda"; T = time.time()
c = AutoencoderKLWan.load_config(B, subfolder = "vae"); vae = AutoencoderKLWan.from_config(c)
if job == "bf16": t = WanTransformer3DModel.from_pretrained(B, subfolder = "transformer", torch_dtype = torch.bfloat16)
else: t = WanTransformer3DModel.from_single_file(hf_hub_download("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"), quantization_config = GGUFQuantizationConfig(compute_dtype = torch.bfloat16), config = B, subfolder = "transformer", torch_dtype = torch.bfloat16)
p = WanPipeline.from_pretrained(B, transformer = t.to(dev), vae = vae, text_encoder = None, tokenizer = None); p.scheduler = type(p.scheduler).from_config(p.scheduler.config, flow_shift = shift); print("PLAIN", job, "loaded", round(time.time() - T, 1), "s", flush = True); s = time.time()
def step(pipe, i, _t, kw): print("PLAIN", job, "step", i + 1, round(time.time() - s, 1), "s, largest", float(kw["latents"].abs().max()), flush = True); return kw
z = p(prompt_embeds = k["prompt"][0].to(dev, torch.bfloat16), negative_prompt_embeds = k["prompt"][1].to(dev, torch.bfloat16), latents = k["noise"].to(dev), width = k["noise"].shape[-1] * 16, height = k["noise"].shape[-2] * 16, num_frames = (k["noise"].shape[2] - 1) * 4 + 1, num_inference_steps = steps, guidance_scale = 5.0, output_type = "latent", callback_on_step_end = step).frames
z = z.float().cpu() * torch.tensor(c["latents_std"]).view(1, -1, 1, 1, 1) + torch.tensor(c["latents_mean"]).view(1, -1, 1, 1, 1)
torch.save({"z": z}, O / f"plain_{job}_{steps}_{shift:g}.pt"); print("PLAIN", job, steps, "shift", p.scheduler.config.flow_shift, "done", round(time.time() - s, 1), "s, mean distance to Studio's latents", float((z - k["z"]).abs().mean()), "of", float(k["z"].abs().mean()), flush = True)
