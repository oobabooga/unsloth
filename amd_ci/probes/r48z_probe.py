#!/usr/bin/env python3
"""Packed 4 and 6 bit INT8 layers: the same, quicker kernel at every start? main against the change."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--starts", default = "3"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "lines": []}; T0 = time.time(); save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
head = Path(os.path.abspath(a.checkout)); work = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r48z"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}; env.update(PYTHONUNBUFFERED = "1")
q = subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "r48z/race3.py"), str(head.parent / "base/studio/backend"), str(head / "studio/backend"), str(work), a.starts], env = env, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True)
for l in q.stdout: print(l, end = "", flush = True); r["lines"].append(l.rstrip())
r.update(rc = q.wait(), min = round((time.time() - T0) / 60, 1)); save()
