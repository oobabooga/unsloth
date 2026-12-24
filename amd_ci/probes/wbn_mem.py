#!/usr/bin/env python3
"""4-bit vision training on the stand-in: peak memory, base against head."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbn8_")); 
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(ck)]))
jobs = [(f"bs{b}", b, []) for b in (2, 3, 4, 5, 7, 12)]
if a.state == "head": jobs += [(f"bs{b}_rows{r}", b, [f"rows={r}"]) for b in (2, 3, 4) for r in (0, 128, 512)] + [(f"bs{b}_tight", b, ["tight=1"]) for b in (2, 5, 7)]
for n in range(3):
  for id, bs, extra in jobs:
    if n == 2 and extra: continue
    name = f"{id}_{n}"; out = work / f"{name}.json"; p = subprocess.run([a.python, str(HERE / "arm.py"), "vision", "ours", str(out), "model=unsloth/Qwen2-VL-2B-Instruct", "bits=4", "vsteps=16", f"bs={bs}", *extra], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(work), timeout = a.timeout)
    obs["runs"][name] = {"rc": p.returncode, "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}, "tail": (p.stdout + p.stderr)[-3000:] if p.returncode else ""}; save()
if a.state == "head":
    e2 = {**env, "UNSLOTH_IS_PRESENT": "1"}; p = subprocess.run([a.python, "-m", "pytest", "-q", "-o", "addopts=", "-rs", "tests/test_nf4_rows_hip.py", "tests/test_bnb_shim.py"], capture_output = True, text = True, env = e2, cwd = str(ck)); obs["tests"] = (p.stdout + p.stderr)[-5000:]; save()
shutil.rmtree(work, ignore_errors = True)
