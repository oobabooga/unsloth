#!/usr/bin/env python3
"""Trial of klein_mmap_win.py (a Windows test script) with the Vulkan build."""
import argparse, json, os, subprocess, sys, urllib.request
from pathlib import Path
p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]; a, _ = p.parse_known_args(); out = Path(a.out).resolve(); W = Path(os.environ["RUNNER_TEMP"]).resolve() / "kmm"; keep = W / "r.json"
if a.state != "base": out.write_text(keep.read_text() if keep.exists() else "{}"); sys.exit(0)
hub = W / "hub"
for r, f in (("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors")):
    d = hub / f"models--{r.replace('/', '--')}/snapshots/x" / f; d.parent.mkdir(parents=True, exist_ok=True); urllib.request.urlretrieve(f"https://huggingface.co/{r}/resolve/main/{f}", d)
q = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parent / "klein_mmap_win.py"), str(out.parent / "kmm")], env=dict(os.environ, HF_HUB_CACHE=str(hub), ACC="vulkan"), capture_output=True, text=True, errors="replace"); print(q.stdout[-6000:], q.stderr[-3000:], flush=True)
s = json.dumps({"rc": q.returncode, "out": q.stdout[-8000:], "err": q.stderr[-2000:]}); keep.write_text(s); out.write_text(s)
for z in (out.parent / "kmm").glob("*.zip"): z.unlink()
import shutil; shutil.rmtree(out.parent / "kmm/sd", ignore_errors=True)
