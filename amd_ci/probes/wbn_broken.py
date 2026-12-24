#!/usr/bin/env python3
"""Windows gfx1151: a working or broken bitsandbytes 0.51.0 beside Unsloth. Which one wins at import, and does training still run."""
import argparse, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": {}}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbnb_")); real = work / "real"
for c in ([a.python, "-m", "pip", "install", "-q"], ["uv", "pip", "install", "--python", a.python]):
    try: p = subprocess.run([*c, "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    except OSError as e: obs["install"] = repr(e); continue
    obs["install"] = [p.returncode, p.stderr[-300:]]
    if p.returncode == 0: break
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUTF8 = "1", PYTHONIOENCODING = "utf-8", UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONPATH = os.pathsep.join([str(real), str(ck)]))
p = subprocess.run([a.python, str(HERE / "broken.py"), str(work / "b")], env = env, cwd = str(work), capture_output = True, text = True, encoding = "utf-8", errors = "replace")
l = [x for x in p.stdout.splitlines() if x.startswith("BROKEN ")]; r = json.loads(l[-1][7:]) if l else {}
obs["runs"] = {k: {"rc": 0 if "losses" in v else 1, "r": v} for k, v in r.items()}; obs["tail"] = "" if r else (p.stdout + p.stderr)[-2500:]; save(); shutil.rmtree(work, ignore_errors = True)
