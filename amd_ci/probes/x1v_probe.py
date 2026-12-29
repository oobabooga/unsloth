#!/usr/bin/env python3
"""Decode buffer of the image VAEs on the processor: one step per picture, decode in one piece, direct convolution on and off."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time, traceback, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "x1v"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
PLAN = json.loads((H / "plan.json").read_text()); out = Path(a.out).resolve(); R = {"state": a.state, "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "base": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "x1v"; W.mkdir(parents = True, exist_ok = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
try:
    z = W / "base.zip"; subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(z), PLAN["base"][0]], check = True); assert hashlib.sha256(z.read_bytes()).hexdigest() == PLAN["base"][1]
    B = W / "released"; B.mkdir()
    with zipfile.ZipFile(z) as f:
        for i in f.infolist():
            if not i.is_dir(): q = B / Path(i.filename).name; q.write_bytes(f.read(i)); q.chmod(0o755)
    import hubpin; hub = hubpin.start(); M = W / "m"; M.mkdir()
    def get(r, n): subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(M / Path(n).name), f"{hub}/unsloth/{r}/resolve/main/{n}"], check = True, env = ENV); return M / Path(n).name
    MODELS = {"klein": (("FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), ("Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf"), ("FLUX.2-dev", "vae/diffusion_pytorch_model.safetensors"), ["--vae-format", "flux2"]),
              "qwen": (("Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf"), ("Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"), ("Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors"), [])}
    for m, (d, t, v, more) in MODELS.items():
        d, t, v = get(*d), get(*t), get(*v); print(m, "files ready", round(time.time() - T0), flush = True)
        for px, direct in ((1024, "off"), (1024, "on"), (1536, "off"), (1536, "on"), (2048, "off")):
            c = {"model": m, "px": px, "direct": direct}; R["cells"].append(c); s = time.time(); log = W / "cell.log"; anon = 0
            with open(log, "w") as f:
                q = subprocess.Popen([str(B / "sd-cli"), "--diffusion-model", str(d), "--llm", str(t), "--vae", str(v), *more, "--diffusion-fa", "--conv-direct", direct, "--vae-on-cpu", "--steps", "1", "--cfg-scale", "1", "-W", str(px), "-H", str(px), "--seed", "42", "-v", "-p", "a red fox in fresh snow", "-o", str(W / "x.png")], stdout = f, stderr = subprocess.STDOUT, env = {**ENV, "LD_LIBRARY_PATH": str(B)})
                while q.poll() is None:
                    if time.time() - s > 900: q.kill()
                    try: anon = max(anon, int(re.search(r"RssAnon:\s+(\d+)", Path(f"/proc/{q.pid}/status").read_text()).group(1)))
                    except Exception: pass
                    time.sleep(.2)
            g = log.read_text(errors = "replace"); c["rc"] = q.returncode; c["anon_mib"] = anon >> 10; c["s"] = round(time.time() - s, 1)
            c["buffer"] = re.findall(r"vae\S* compute buffer size: ([\d.]+ MB\(\w+\))", g, re.I); c["lines"] = [l[-200:] for l in g.splitlines() if re.search(r"decode_first_stage completed|decode graph completed|\[E\]|conv.direct|vae.*(CPU|cpu)", l, re.I)][:8]
            if not c["buffer"]: c["tail"] = g[-1500:]
            print(json.dumps(c)[:900], flush = True); save()
        for x in (d, t, v): x.unlink()
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
