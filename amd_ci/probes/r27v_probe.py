#!/usr/bin/env python3
"""MiniMax-H3 video decoder alone on gfx1151 under Windows. Head state only: fetch, how the padded weights are placed (fresh processes), then the decodes."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--minutes", type = float, default = 40); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state}
out.parent.mkdir(parents = True, exist_ok = True); save = lambda: out.write_text(json.dumps(R, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
t0 = time.time(); here = Path(__file__).resolve().parent / "r27v"; e = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; e.update(HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUTF8 = "1"); B = str(Path(a.checkout).resolve() / "studio/backend"); D = out.parent / "r27v"; tiny = e.get("R27V_TINY") == "1"
if not tiny:
    for args in (["fetch", "unsloth/MiniMax-H3-GGUF", "--allow", "vae/official/minimax_h3_video_vae_fp16.safetensors"], ["fetch", "MiniMaxAI/MiniMax-H3", "--allow", "vae/config.json"]):
        q = subprocess.run([sys.executable, str(here / "hubpin.py"), *args, "--limit-min", "10"], env = e, capture_output = True, text = True, encoding = "utf-8", errors = "replace"); print((q.stdout + q.stderr)[-900:], flush = True); R.setdefault("fetch", []).append(q.returncode)
    e["HF_ENDPOINT"] = "https://huggingface.co"
def run(name, limit, *args):
    try: rc = subprocess.run([sys.executable, "-u", str(here / "dec3.py"), B, str(D / name), *args], env = e, timeout = limit).returncode
    except subprocess.TimeoutExpired: rc = "timeout"
    f = D / name; return rc, json.loads(f.read_text(encoding = "utf-8")) if f.exists() else {}
R["place"] = {}
for r, order in enumerate((("main", "early", "card", "pinned"), ("pinned", "card", "early", "main"))):
    for m in order:
        rc, j = run(f"load_{m}_{r}.json", 180, "load", m, "2" if r == 0 else "0"); R["place"].setdefault(m, []).append(j.get("load") or rc); save()
R["rc"], j = run("dec.json", 2700, "all", str(max(6, a.minutes - (time.time() - t0) / 60))); R.update(j); save()
