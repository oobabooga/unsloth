#!/usr/bin/env python3
"""MiniMax-H3 video decoder of the patched tree alone on gfx1151. Head state: the kernel test on the card, then r27mc/dec2.py."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state}
out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R), encoding = "utf-8")
if a.state != "head": sys.exit(0)
here = Path(__file__).resolve().parent / "r27mc"; e = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; e["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"; e["PYTHONUTF8"] = "1"; B = Path(a.checkout).resolve() / "studio/backend"
for args in (["fetch", "unsloth/MiniMax-H3-GGUF", "--allow", "vae/official/minimax_h3_video_vae_fp16.safetensors"], ["fetch", "MiniMaxAI/MiniMax-H3", "--allow", "vae/config.json"]):
    q = subprocess.run([sys.executable, str(here / "hubpin.py"), *args, "--limit-min", "10"], env = e, capture_output = True, text = True, encoding = "utf-8", errors = "replace"); print((q.stdout + q.stderr)[-1200:], flush = True); R.setdefault("fetch", []).append(q.returncode)
e["HF_ENDPOINT"] = "https://huggingface.co"
lp = str(out.parent / "pt"); subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", lp, "pytest"], env = e, timeout = 300)
q = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs", "tests/test_video_minimax_h3_vae_rocm_one_tile.py"], cwd = B, env = {**e, "PYTHONPATH": lp}, capture_output = True, text = True, encoding = "utf-8", errors = "replace"); R["tests"] = (q.stdout + q.stderr)[-1500:]; print(R["tests"], flush = True)
J = out.parent / "r27mc" / "dec.json"; R["rc"] = subprocess.run([sys.executable, "-u", str(here / "dec2.py"), str(B), str(J)], env = e, timeout = 2700).returncode
if J.exists(): R.update(json.loads(J.read_text(encoding = "utf-8")))
out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
