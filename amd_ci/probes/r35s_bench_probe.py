#!/usr/bin/env python3
"""Runs r35s/swapbench.py with the patched tree on the card, twice. --plan is not used."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "runs": []}; out.write_text(json.dumps(r))
if a.state != "head": sys.exit(0)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k}; H = Path(__file__).resolve().parent / "r35s"; W = str(Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r35sb"); T = time.time(); be = str(Path(os.path.abspath(a.checkout)) / "studio/backend")
for n in (1, 2):
    c = subprocess.run([sys.executable, "-u", str(H / "swapbench.py"), be, "cuda", W], env = {**env, "PYTHONPATH": be, "PYTHONUTF8": "1"}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace"); print(c.stdout[-9000:], flush = True); (out.parent / f"bench{n}.txt").write_text(c.stdout, encoding = "utf-8"); r["runs"].append({"name": f"bench{n}", **({"error": c.stdout[-600:]} if c.returncode else {})})
r["min"] = round((time.time() - T) / 60, 1); out.write_text(json.dumps(r, indent = 1))
