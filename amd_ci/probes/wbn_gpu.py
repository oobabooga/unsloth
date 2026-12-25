#!/usr/bin/env python3
"""Does `import unsloth` find the GPU every time? main and the branch in turn, three processes at a time."""
import argparse, io, json, os, shutil, subprocess, sys, tarfile, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--state", required = True); ap.add_argument("--checkout", required = True); ap.add_argument("--out", required = True, type = Path); ap.add_argument("--python", default = sys.executable); ap.add_argument("--timeout", type = int, default = 1200)
a = ap.parse_args(); ck = Path(a.checkout).resolve(); obs = {"state": a.state, "runs": []}; save = lambda: a.out.write_text(json.dumps(obs, indent = 1, default = str), encoding = "utf-8"); save()
BASE = "9cf236600d9b36df1eabba86548fb64a48988d04"
work = Path(tempfile.mkdtemp(prefix = "wbng_"))
if a.state == "base": obs["runs"] = [{"rc": 0}] * 8; save(); sys.exit(0)
p = subprocess.run(["git", "-C", str(ck), "archive", BASE, "unsloth"], capture_output = True)
if p.returncode: subprocess.run(["git", "-C", str(ck), "fetch", "--depth", "1", "https://github.com/unslothai/unsloth", BASE], capture_output = True); p = subprocess.run(["git", "-C", str(ck), "archive", BASE, "unsloth"], capture_output = True)
obs["archive"] = [p.returncode, p.stderr.decode()[-300:]]; save(); tarfile.open(fileobj = io.BytesIO(p.stdout)).extractall(work / "main")
env = {k: v for k, v in os.environ.items() if not k.startswith("UNSLOTH_BNB_SHIM")}; env.update(PYTHONUNBUFFERED = "1", PYTHONIOENCODING = "utf-8", PYTHONUTF8 = "1")
CODE = """
import json, time, unsloth, torch, os
ok = torch.cuda.is_available(); d = dict(ok = ok, file = os.path.dirname(unsloth.__file__), count = torch.cuda.device_count())
if ok:
    x = torch.randn(4096, 4096, device = "cuda"); t = time.time()
    while time.time() - t < 3: y = x @ x; torch.cuda.synchronize()
print("OUT " + json.dumps(d), flush = True)
"""
def one(job):
    n, arm = job; e = {**env, "PYTHONPATH": str(work / "main" if arm.startswith("main") else ck)}
    if arm == "main_shim": e.update(UNSLOTH_BNB_SHIM = "1")
    t = time.time(); p = subprocess.run([a.python, "-c", CODE], capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = e, cwd = str(work), timeout = a.timeout)
    o = [json.loads(l[4:]) for l in p.stdout.splitlines() if l.startswith("OUT ")]
    obs["runs"].append({"arm": arm, "n": n, "rc": p.returncode, "at": round(t), "sec": round(time.time() - t, 1), **(o[0] if o else {}), "tail": (p.stdout[-600:] + p.stderr[-900:]) if p.returncode or not (o and o[0]["ok"]) else ""}); save()
stop = time.time() + 60 * 42
with ThreadPoolExecutor(3) as pool: list(pool.map(lambda j: one(j) if time.time() < stop else None, [(n, arm) for n in range(160) for arm in ("main", "branch", "main_shim", "branch")]))
shutil.rmtree(work, ignore_errors = True)
