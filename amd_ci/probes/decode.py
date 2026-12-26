"""klein 4B on the CPU: Winograd switch 0 / 1 / 1 / 0. decode.py SD-CLI OUTDIR [THREADS] [plan...]; plan item = px:steps"""
import json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np, psutil
from PIL import Image
from huggingface_hub import hf_hub_download as dl
cli, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
thr = int(sys.argv[3]) if len(sys.argv) > 3 and int(sys.argv[3]) else (psutil.cpu_count(logical=False) if psutil.cpu_count() > 4 else psutil.cpu_count())
plan = sys.argv[4:] or ["512:1", "1024:1", "512:4"]
dit = dl("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"); llm = dl("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"); vae = dl("unsloth/FLUX.2-dev", "vae/diffusion_pytorch_model.safetensors")
def pic(px, steps, sw, tag):
    f = out / f"{tag}.png"; lf = out / f"{tag}.log"; peak = 0; t = time.time()
    c = [str(cli), "--diffusion-model", dit, "--llm", llm, "--vae", vae, "--vae-format", "flux2", "--diffusion-fa", "--mmap", "--threads", str(thr), "--steps", str(steps), "--cfg-scale", "1",
         "-W", str(px), "-H", str(px), "--seed", "42", "-v", "-p", "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", "-o", str(f)]
    with open(lf, "w") as h:
        p = subprocess.Popen(c, stdout=h, stderr=subprocess.STDOUT, env={**os.environ, "GGML_CPU_CONV_WINOGRAD": sw}, cwd=cli.parent)
        q = psutil.Process(p.pid)
        while p.poll() is None:
            try: m = q.memory_info(); peak = max(peak, getattr(m, "private", 0) or m.rss - getattr(m, "shared", 0))
            except psutil.Error: pass
            time.sleep(.05)
    wall = time.time() - t; o = lf.read_text(errors="replace")
    if p.returncode: print(o[-4000:]); sys.exit(f"sd-cli rc {p.returncode}")
    g = lambda r: (re.findall(r, o) or [None])[-1]
    print("REC", json.dumps({"tag": tag, "px": px, "steps": steps, "switch": sw, "threads": thr, "wall": round(wall, 1), "steps_s": g(r"sampling completed, taking ([\d.]+)s"),
          "decode_s": float(g(r"decode_first_stage completed, taking ([\d.]+)s") or 0), "peak_gb": round(peak / 2**30, 3), "backend": Path(g(r"loaded CPU backend from (\S+)") or "static").name}), flush=True)
    return np.asarray(Image.open(f).convert("RGB")).astype(int)
for item in plan:
    px, steps = map(int, item.split(":")); P = {}
    for sw, n in (("0", "m1"), ("1", "p1"), ("1", "p2"), ("0", "m2")): P[n] = pic(px, steps, sw, f"{px}_{steps}_{n}")
    for a, b in (("m1", "m2"), ("m1", "p1"), ("p1", "p2")):
        d = abs(P[a] - P[b]); print("DIFF", item, a, b, "max", d.max(), "share>1", float((d > 1).mean()), "mean", round(float(d.mean()), 5), "std", round(float(P[a].std()), 1), flush=True)
print("DONE")
