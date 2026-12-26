#!/usr/bin/env python3
"""FLUX.3 klein Q6_K in Studio with one set of starting numbers in two layouts, INT8 and 16-bit text encoder."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); D = out.parent; D.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "runs": []}; H = Path(__file__).resolve().parent / "r30i"; sys.path.insert(0, str(H)); out.write_text(json.dumps(r))
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r30i"; tmp.mkdir(parents = True, exist_ok = True); be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; hf = str(tmp / "hf")
os.environ["HUBPIN_MIRROR"] = os.environ.get("HF_ENDPOINT") or "https://huggingface.co"; import hubpin; url = hubpin.start()
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = hf, HF_HUB_CACHE = hf + "/hub", HF_XET_CACHE = hf + "/xet", HF_ASSETS_CACHE = hf + "/assets", HF_ENDPOINT = url, HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", UNSLOTH_IS_PRESENT = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_STUDIO_HOME = str(tmp / "home"))
env["PYTHONPATH"] = os.pathsep.join([str(be), *filter(None, [os.environ.get("PYTHONPATH")])]); T0 = time.time(); W = re.compile(r"NOISE|PIC |STATUS|SIGMAS|diffusion\.loaded|te_prequant|Error|VOID|upsampler")
for te, plan in (("int8", "picture:0,picture:1,tokens:0,tokens:1,picture:0"), ("off", "picture:0,picture:1")):
    with open(D / f"log_{te}.txt", "w", encoding = "utf-8") as lf:
        q = subprocess.Popen([sys.executable, str(H / "arm.py"), te, str(D), plan], cwd = be, env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace")
        for line in q.stdout:
            lf.write(line); lf.flush()
            if W.search(line): print(line[:600], end = "", flush = True)
        q.wait()
    f = D / f"arm_{te}.json"; r["runs"].append(json.loads(f.read_text()) if f.exists() else {"encoder": te, "error": f"no result, exit {q.returncode}"}); out.write_text(json.dumps(r, indent = 1))
print("done", round((time.time() - T0) / 60, 1), "min")
