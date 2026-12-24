#!/usr/bin/env python3
"""4-bit vision training on the stand-in: peak memory, base against head."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbn8_")); 
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(ck)]))
M = "model=unsloth/Qwen3-0.6B"
if a.state == "head":
  for name, args in (("t4", ["bits=4"]), ("n4", ["bits=4", "refuse=1"]), ("t16", ["bits=16"]), ("n16", ["bits=16", "refuse=1"])):
    out = work / f"{name}.json"; p = subprocess.run([a.python, str(HERE / "arm.py"), "sft", "ours", str(out), M, "steps=12", "save=0", "prof=1", *args], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(work), timeout = a.timeout)
    obs["runs"][name] = {"rc": p.returncode, "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}, "tail": (p.stdout + p.stderr)[-3000:] if p.returncode else ""}; save()
shutil.rmtree(work, ignore_errors = True)
