#!/usr/bin/env python3
"""4-bit vision training on the stand-in: peak memory, base against head."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbn8_")); 
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(ck)]))
if a.state == "head":
  p = subprocess.run([a.python, "-m", "pytest", "-q", "-o", "addopts=", "-rf", "tests/test_nf4_rows_hip.py", "tests/test_bnb_shim.py", "tests/test_bnb_shim_gpu.py", "tests/test_bnb_shim_rows_gpu.py", "tests/test_bnb_shim_matmul4bit_checkpoint.py"], capture_output = True, text = True, env = env, cwd = str(ck), timeout = a.timeout); obs["tests"] = p.stdout[-2500:]; save()
for n in range(4):
    name = f"v{n}"; out = work / f"{name}.json"; p = subprocess.run([a.python, str(HERE / "arm.py"), "vision", "ours", str(out), "model=unsloth/Qwen2-VL-2B-Instruct", "bits=4", "vsteps=23", *(["vprof=1"] if n == 3 else [])], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(work), timeout = a.timeout)
    obs["runs"][name] = {"rc": p.returncode, "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}, "tail": (p.stdout + p.stderr)[-3000:] if p.returncode else ""}; save()
for name, args in (("text4", ["sft", "ours", "model=unsloth/Llama-3.2-1B-Instruct-unsloth-bnb-4bit", "steps=20", "save=0"]),):
  for n in range(2):
    out = work / f"{name}{n}.json"; p = subprocess.run([a.python, str(HERE / "arm.py"), *args[:2], str(out), *args[2:]], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(work), timeout = a.timeout)
    obs["runs"][name + str(n)] = {"rc": p.returncode, "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}, "tail": (p.stdout + p.stderr)[-3000:] if p.returncode else ""}; save()
shutil.rmtree(work, ignore_errors = True)
