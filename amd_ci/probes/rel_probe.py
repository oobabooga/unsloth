#!/usr/bin/env python3
"""Two versions of Unsloth Studio, installed without PyTorch on Windows, used in turn: old, new, new, old."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "rel"; p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--old", required = True); p.add_argument("--new", required = True)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); r = {"state": a.state, "lines": [], "rc": None}; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "rel"; tmp.mkdir(parents = True, exist_ok = True)
def save(): out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
save()
if a.state == "head":
    env = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUTF8 = "1")
    for repo, f in (("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), ("unsloth/Qwen3.5-0.8B-GGUF", "Qwen3.5-0.8B-UD-Q4_K_XL.gguf"), ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf")):
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "30"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); r.setdefault("fetch", []).append([repo, f, q.returncode, round(time.time() - t), (q.stdout + q.stderr)[-300:]]); save()
    e = dict(env, CLEAN_HF_HOME = str(tmp / "hf"), REL_MAX_GB = "60", REL_MIN = "75"); q = subprocess.Popen([sys.executable, "-u", str(H / "rel.py"), str(tmp / "out"), str(tmp / "st"), a.old, a.new], env = e, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace")
    for l in q.stdout: r["lines"].append(l.rstrip()[:900]); print(l, end = "", flush = True); len(r["lines"]) % 20 or save()
    r["rc"] = q.wait()
    for f in (tmp / "out").glob("*.*"):
        if f.suffix in (".png", ".mp4", ".json") and f.stat().st_size < 3e7: shutil.copy(f, out.with_name("rel_" + f.name))
    for f in (tmp / "out").glob("*/*.log"): shutil.copy(f, out.with_name(f"rel_{f.parent.name}_{f.name}"))
save()
