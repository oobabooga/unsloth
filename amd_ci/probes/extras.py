"""The other models with 3x3 convolutions: SD 1.5 (UNet), its small decoder, ControlNet, the upscaler. extras.py SD-CLI OUTDIR THREADS START-PICTURE"""
import os, re, subprocess, sys, time, urllib.request
from pathlib import Path
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download as dl
cli, out, thr, pic = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3], str(Path(sys.argv[4]).resolve()); out.mkdir(parents=True, exist_ok=True)
sd = dl("Comfy-Org/stable-diffusion-v1-5-archive", "v1-5-pruned-emaonly-fp16.safetensors"); tae = dl("madebyollin/taesd", "diffusion_pytorch_model.safetensors")
cn = dl("comfyanonymous/ControlNet-v1-1_fp16_safetensors", "control_v11p_sd15_canny_fp16.safetensors"); up = out / "up.pth"
urllib.request.urlretrieve("https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", up)
gen = ["-m", sd, "--steps", "20", "--cfg-scale", "7", "-W", "512", "-H", "512", "--seed", "42", "-p", "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo"]
small = out / "small.png"; Image.open(pic).convert("RGB").resize((256, 256)).save(small)
for n, a in (("sd15", gen), ("sd15_taesd", gen + ["--taesd", tae]), ("sd15_control", gen + ["--control-net", cn, "--control-image", pic]), ("upscale", ["-M", "upscale", "--upscale-model", str(up), "-i", str(small)])):
    P = {}
    for sw, t in (("0", "m1"), ("1", "p1"), ("1", "p2"), ("0", "m2")):
        f = out / f"{n}_{t}.png"; t0 = time.time()
        r = subprocess.run([str(cli), *a, "--threads", thr, "-v", "-o", str(f)], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=cli.parent, env={**os.environ, "GGML_CPU_CONV_WINOGRAD": sw})
        o = r.stdout + r.stderr; (out / f"{n}_{t}.log").write_text(o, encoding="utf-8")
        g = lambda p: (re.findall(p, o) or [None])[-1]
        print("EXTRA", n, "switch", sw, "rc", r.returncode, "wall", round(time.time() - t0, 1), "steps", g(r"sampling completed, taking ([\d.]+)s"), "decode", g(r"decode_first_stage completed, taking ([\d.]+)s"), "" if f.exists() else o[-300:].replace("\n", " | "), flush=True)
        if f.exists(): P[t] = np.asarray(Image.open(f).convert("RGB")).astype(int)
    for x, y in (("m1", "m2"), ("m1", "p1")):
        if x in P and y in P: d = abs(P[x] - P[y]); print("EXTRADIFF", n, x, y, "max", d.max(), "share>1", round(float((d > 1).mean()), 5), "mean", round(float(d.mean()), 4), "std", round(float(P[x].std()), 1), flush=True)
print("DONE extras")
