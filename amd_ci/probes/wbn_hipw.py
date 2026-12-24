#!/usr/bin/env python3
"""The Radeon 4-bit kernel on Windows and compiled vision training: main against the branch; then the card tests of the branch."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbnh_"))
p = subprocess.run([a.python, str(HERE / "run_hip.py"), str(ck), str(work), "ours"], capture_output = True, text = True, encoding = "utf-8", errors = "replace"); obs["out"] = p.stdout[-6000:] + p.stderr[-2000:]
obs["hip"] = json.loads((work / "hip.json").read_text(encoding = "utf-8")) if (work / "hip.json").exists() else {}; save()
if a.state == "head":
    env = dict(os.environ, PYTHONPATH = str(ck), PYTHONUTF8 = "1", UNSLOTH_IS_PRESENT = "1")
    p = subprocess.run([a.python, "-m", "pytest", "-q", "-o", "addopts=", "-rs", "tests/test_nf4_rows_hip.py", "tests/test_bnb_shim.py", "tests/test_bnb_shim_windows_int8.py", "tests/test_bnb_shim_triton_off.py"], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(ck)); obs["tests"] = (p.stdout + p.stderr)[-6000:]; save()
shutil.rmtree(work, ignore_errors = True)
