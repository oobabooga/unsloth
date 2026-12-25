#!/usr/bin/env python3
"""Training speed with torch.compile's recursive dict tag guards on and off, in turn."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbn8_")); 
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(ck)]))
if a.state == "base": obs["runs"] = {str(n): {"rc": 0, "r": {}} for n in range(8)}; save(); sys.exit(0)
for n in range(-1, 6):
    for id, sc, extra in (("text", "sft", ["model=unsloth/Qwen3-0.6B", "bits=4", "steps=40", "save=0", "bs=1", "len=256"]), ("vision", "vision", ["model=unsloth/Qwen2-VL-2B-Instruct", "bits=4", "vsteps=24", "bs=1"])):
        for flag in (("on", "off") if n % 2 == 0 else ("off", "on")):
            name = f"{id}_{flag}_{n}"; out = work / f"{name}.json"; p = subprocess.run([a.python, str(HERE / "arm.py"), sc, "ours", str(out), *extra, f"flag={flag}"], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(work), timeout = a.timeout)
            obs["runs"][name] = {"rc": p.returncode, "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}, "tail": (p.stdout + p.stderr)[-3000:] if p.returncode else ""}; save()
shutil.rmtree(work, ignore_errors = True)
