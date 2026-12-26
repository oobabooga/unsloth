#!/usr/bin/env python3
"""Runs from the head state only: base and head checkouts in turn, same tests, counts exits that hang."""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
for a in ("--state", "--checkout", "--out"): ap.add_argument(a, required = True)
ap.add_argument("--python", default = sys.executable); ap.add_argument("--n", type = int, default = 8)
a, _ = ap.parse_known_args()
out = Path(a.out).resolve(); obs = {"state": a.state, "runs": []}
root = Path(a.checkout).resolve().parent
ARMS = {"alone": ["tests/test_diffusion_lora_files.py"], "after another file": ["tests/test_diffusion_lora_addmm.py", "tests/test_diffusion_lora_files.py"]}
def one(side, arm, i):
    x = out.parent / f"rate_{side}_{i}_{len(obs['runs'])}.xml"; t = time.time()
    p = subprocess.Popen([a.python, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"--junitxml={x}", *ARMS[arm]], cwd = root / side / "studio" / "backend", stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
    done = None; hung = False
    while p.poll() is None and time.time() - t < 240:
        if done is None and x.is_file() and x.read_text(encoding = "utf-8", errors = "replace").rstrip().endswith("</testsuites>"): done = time.time()
        if done and time.time() - done > 40: hung = True; break
        time.sleep(0.5)
    if p.poll() is None: subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output = True)
    s = x.read_text(encoding = "utf-8", errors = "replace") if x.is_file() else ""
    m = re.search(r'errors="(\d+)" failures="(\d+)" skipped="(\d+)" tests="(\d+)"', s)
    failed = re.findall(r'name="([^"]+)"[^>]*><failure', s)
    r = dict(side = side, arm = arm, hung = hung, finished = bool(done or p.returncode in (0, 1)), rc = p.returncode, counts = m.groups() if m else None, failed = failed, s = round(time.time() - t, 1))
    obs["runs"].append(r); print(r, flush = True); out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
if a.state == "head":
    for i in range(a.n):
        for side in (("base", "head") if i % 2 == 0 else ("head", "base")): one(side, "alone", i)
    for i in range(3):
        for side in ("base", "head"): one(side, "after another file", i)
out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
