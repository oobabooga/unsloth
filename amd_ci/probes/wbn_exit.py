#!/usr/bin/env python3
"""Does Python end cleanly after a short 4-bit vision training? The package and the stand-in on main, and the branch; three processes at a time."""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1200)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); HERE = Path(__file__).resolve().parent; obs = {"state": a.state, "runs": []}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
work = Path(tempfile.mkdtemp(prefix = "wbnx_")); real = work / "real"
for c in ([a.python, "-m", "pip", "install", "-q"], ["uv", "pip", "install", "--python", a.python]):
    try: p = subprocess.run([*c, "--no-deps", "--target", str(real), "bitsandbytes==0.51.0"], capture_output = True, text = True)
    except OSError: continue
    obs["real_install"] = [p.returncode, p.stderr[-300:]]
    if p.returncode == 0: break
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1", PYTHONFAULTHANDLER = "1")
def one(job):
    n, arm, extra = job; out = work / f"{arm}_{n}.json"; e = {**env, "PYTHONPATH": os.pathsep.join([str(ck), str(real)]), "UNSLOTH_COMPILE_LOCATION": str(work / f"cc_{n % 3}_{arm}")}
    t = time.time(); p = subprocess.run([a.python, str(HERE / "arm.py"), "vision", arm, str(out), "model=unsloth/Qwen2-VL-2B-Instruct", "bits=4", "vsteps=6", *extra], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = e, cwd = str(work), timeout = a.timeout)
    r = json.loads(out.read_text(encoding = "utf-8")) if out.exists() else {}
    obs["runs"].append({"arm": arm, "n": n, "rc": p.returncode, "ok": r.get("ok"), "shim": r.get("shim"), "sec": round(time.time() - t), "tail": (p.stdout[-300:] + p.stderr[-2500:]) if p.returncode else ""}); save()
jobs = [(n, arm, []) for n in range(45) for arm in (("real", "ours") if a.state == "base" else ("ours",))]; one((900, "ours", []))
stop = time.time() + 60 * (40 if a.state == "base" else 24)
with ThreadPoolExecutor(3) as pool: list(pool.map(lambda j: one(j) if time.time() < stop else None, jobs))
shutil.rmtree(work, ignore_errors = True)
