#!/usr/bin/env python3
"""LTX-2.5's text encoder and the disk. Head state only: fetches the public encoder file, then runs r27p/enc.py."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--minutes", type = float, default = 30); p.add_argument("--what", default = "copy"); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state}
out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R), encoding = "utf-8")
if a.state != "head": sys.exit(0)
here = Path(__file__).resolve().parent / "r27p"; e = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; e["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"; e["PYTHONUTF8"] = "1"; t = time.time()
if os.environ.get("R27P_TINY") != "1":
    q = subprocess.run([sys.executable, str(here / "hubpin.py"), "fetch", "unsloth/LTX-2.5-FP8", "--allow", "LTX-2.5-text_encoder-INT8-ConvRot.safetensors", "text_encoder/*.json", "tokenizer/*", "--limit-min", "20"], env = e, capture_output = True, text = True, errors = "replace")
    print((q.stdout + q.stderr)[-1500:], flush = True); R["fetch"] = [q.returncode, round(time.time() - t)]; e["HF_ENDPOINT"] = "https://huggingface.co"
for what in (os.environ.get("R27P_WHAT") or a.what).split(","):
    J = out.parent / "r27p" / f"{what}.json"; left = a.minutes - (time.time() - t) / 60
    if left < 3: R[what] = {"errors": ["no time"]}; continue
    q = subprocess.run([sys.executable, "-u", str(here / "enc.py"), what, str(Path(a.checkout).resolve() / "studio" / "backend"), str(J), str(left)], env = e)
    R[what] = json.loads(J.read_text(encoding = "utf-8")) if J.exists() else {}; R[what]["rc"] = q.returncode; out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
