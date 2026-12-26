#!/usr/bin/env python3
"""MiniMax-H3 video decoder alone on gfx1151. Head state only: fetches the two model files and two public clips, then runs r27m/dec.py."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--minutes", type = float, default = 30); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state}
out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R), encoding = "utf-8")
if a.state != "head": sys.exit(0)
here = Path(__file__).resolve().parent / "r27m"; e = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; e["PYTHONPATH"] = str(here); e["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"; t = time.time()
if os.environ.get("R27M_TINY") != "1":
    for args in (["fetch", "unsloth/MiniMax-H3-GGUF", "--allow", "vae/official/minimax_h3_video_vae_fp16.safetensors"], ["fetch", "MiniMaxAI/MiniMax-H3", "--allow", "vae/config.json", "assets/t2va_2k.mp4"]):
        q = subprocess.run([sys.executable, str(here / "hubpin.py"), *args, "--limit-min", "8"], env = e, capture_output = True, text = True); print((q.stdout + q.stderr)[-1500:], flush = True); R.setdefault("fetch", []).append([q.returncode, round(time.time() - t)])
    e["HF_ENDPOINT"] = "https://huggingface.co"
J = out.parent / "r27m" / "dec.json"; q = subprocess.run([sys.executable, "-u", str(here / "dec.py"), str(Path(a.checkout).resolve() / "studio/backend"), str(J), str(max(5, a.minutes - (time.time() - t) / 60))], env = e)
R["rc"] = q.returncode; R["fetch_s"] = round(time.time() - t)
if J.exists(): R.update(json.loads(J.read_text(encoding = "utf-8")))
out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
