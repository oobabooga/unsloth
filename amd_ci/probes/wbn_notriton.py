#!/usr/bin/env python3
"""Accuracy of the plain torch loss against fp64, and one optimizer test, base against head."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1200)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbn9_")); env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", UNSLOTH_IS_PRESENT = "1")
sub = lambda cmd, cwd: subprocess.run([a.python, *map(str, cmd)], capture_output = True, text = True, env = env, cwd = str(cwd), timeout = a.timeout)
p = sub(["-m", "pytest", "-q", "-o", "addopts=", "tests/test_bnb_shim_adam8bit_gpu.py", "tests/test_bnb_shim.py", "-k", "multi_tensor or together or lion or torch_adam"], ck); obs["tests"] = p.stdout[-2500:]; save()
if a.state == "head":
    shutil.copy(HERE / "new/oracle.py.txt", work / "oracle.py"); shutil.copy(HERE / "new/fused_linear.py.txt", work / "fl_new.py")
    p = sub(["oracle.py", work / "fl_new.py"], work); obs["oracle"] = p.stdout[-6000:]; obs["err"] = p.stderr[-2500:]; save()
shutil.rmtree(work, ignore_errors = True)
