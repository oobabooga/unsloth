#!/usr/bin/env python3
"""LLM.int8 checkpoints with the installed package, base against head."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1800)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbn8_")); real = work / "real"
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONPATH = os.pathsep.join([str(ck), str(real)]), UNSLOTH_BNB_SHIM = "0")
for c in ([a.python, "-m", "pip", "install", "-q"], ["uv", "pip", "install", "--python", a.python]):
    try: p = subprocess.run([*c, "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    except OSError as e: obs["real_install"] = repr(e); continue
    obs["real_install"] = [p.returncode, p.stderr[-300:]]
    if p.returncode == 0: break
out = work / "r.json"; p = subprocess.run([a.python, str(HERE / "int8ck_arm.py"), str(out)], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, cwd = str(work), timeout = a.timeout)
obs["runs"]["real"] = {"rc": p.returncode, "r": json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}, "tail": (p.stdout + p.stderr)[-3000:] if p.returncode else ""}; save(); shutil.rmtree(work, ignore_errors = True)
