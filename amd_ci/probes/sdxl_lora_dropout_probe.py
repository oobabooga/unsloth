#!/usr/bin/env python3
"""Probe: real SDXL, a LoRA file that names lora_dropout 0.1, one seed drawn twice through this checkout's loader."""
import argparse, json, sys, tempfile, time, traceback
from pathlib import Path


def run(backend, obs):
    sys.path.insert(0, str(backend))
    import diffusers, numpy as np, peft, torch
    from diffusers import StableDiffusionXLPipeline
    from safetensors.torch import save_file
    from core.inference import diffusion_lora_files as lf

    obs.update(module=str(lf.__file__), torch=torch.__version__, hip=getattr(torch.version, "hip", None),
               gpu=torch.cuda.get_device_name(0), diffusers=diffusers.__version__, peft=peft.__version__)
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    pipe.vae.to(torch.float32)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    pipe.unet.eval()
    targets = [n for n, m in pipe.unet.named_modules()
               if isinstance(m, torch.nn.Linear) and n.endswith(("to_q", "to_k", "to_v"))]
    obs["layers"] = len(targets)
    tmp = tempfile.mkdtemp()

    def write(drop):
        g, st = torch.Generator().manual_seed(3), {}
        for n in targets:
            w = pipe.unet.get_submodule(n).weight
            st[f"unet.{n}.lora.down.weight"] = torch.randn(8, w.shape[1], generator=g) / 8
            st[f"unet.{n}.lora.up.weight"] = torch.randn(w.shape[0], 8, generator=g) * 0.01
        cfg = {"r": 8, "lora_alpha": 8, "target_modules": targets, "lora_dropout": drop}
        path = f"{tmp}/lora_{drop}.safetensors"
        save_file(st, path, metadata={"lora_adapter_metadata": json.dumps({f"unet.{k}": v for k, v in cfg.items()})})
        return path

    def draw():
        torch.cuda.synchronize()
        t = time.perf_counter()
        lat = pipe("a red lighthouse on a cliff at dusk", num_inference_steps=12, height=768, width=768,
                   generator=torch.Generator("cpu").manual_seed(42), output_type="latent").images
        with torch.no_grad():
            im = pipe.vae.decode(lat.float() / pipe.vae.config.scaling_factor).sample
        obs.setdefault("seconds", []).append(round(time.perf_counter() - t, 2))
        return ((im[0].float().nan_to_num(9).clamp(-1, 1) + 1) * 127.5).round().byte().cpu().numpy()

    def diff(a, b):
        d = np.abs(a.astype(int) - b.astype(int))
        return {"mean": round(float(d.mean()), 4), "max": int(d.max()), "pixels": int((d.max(0) > 0).sum())}

    def attach(path, w=1.0):
        lf.load_adapter(pipe, path, "style", "sdxl")
        lf.set_adapter_weights(pipe, ["style"], [w])

    bare, res = draw(), obs.setdefault("diffs", {})
    dropped, plain = write(0.1), write(0.0)
    attach(plain)
    p = draw()
    res["control: trained without dropout, twice"] = diff(p, draw())
    res["control: LoRA against no LoRA"] = diff(p, bare)
    lf.unload_adapters(pipe)
    attach(dropped)
    obs["live_dropouts"] = sum(isinstance(m, torch.nn.Dropout) and m.training and m.p > 0 for m in pipe.unet.modules())
    a = draw()
    res["dropout file, twice"] = diff(a, draw())
    res["dropout file against the same LoRA without"] = diff(a, p)
    lf.set_adapter_weights(pipe, ["style"], [0.5])
    res["at half strength, twice"] = diff(draw(), draw())
    lf.unload_adapters(pipe)
    attach(dropped)
    res["taken off and put on again"] = diff(a, draw())
    for block in pipe.unet.modules():
        if type(block).__name__ == "BasicTransformerBlock":
            block.compile()
    draw()
    res["compiled, twice"] = diff(draw(), draw())


ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True)
ap.add_argument("--checkout", required=True, type=Path)
ap.add_argument("--out", required=True, type=Path)
args = ap.parse_args()
obs = {"state": args.state}
try:
    run(args.checkout / "studio/backend", obs)
except Exception:
    obs["error"] = traceback.format_exc()[-1500:]
args.out.write_text(json.dumps(obs, indent=2), encoding="utf-8")
