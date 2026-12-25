#!/usr/bin/env python3
"""The issue's script as it is, in fresh processes, with and without the setting."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--minutes", type = float, default = 18); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "runs": []}; T = time.time(); save = lambda: out.write_text(json.dumps(r, indent = 1))
if a.state != "head": save(); sys.exit(0)
n = 0
while (time.time() - T) / 60 < a.minutes:
    arm = ("plain", "setting")[n % 2]; q = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "r23u_issue/rocm_repro.py")], env = dict(os.environ, **({"GPU_PINNED_MIN_XFER_SIZE": "4194304"} if arm == "setting" else {})), stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 900); r["runs"].append({"arm": arm, "rc": q.returncode, "out": q.stdout[-1500:]}); print("RUN", n, arm, q.returncode, "\n" + q.stdout[-900:], flush = True); save(); n += 1; time.sleep(3)
