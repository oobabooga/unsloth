#!/usr/bin/env python3
"""Copies from the GPU to RAM under memory shortage: do they change other RAM of the program? Fresh processes, plain and with GPU_PINNED_MIN_XFER_SIZE=4194304 in turn."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--minutes", type = float, default = 17); p.add_argument("--runs", type = int, default = 22); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); r = {"state": a.state, "runs": []}; T = time.time(); save = lambda: out.write_text(json.dumps(r, indent = 1))
if a.state != "head": save(); sys.exit(0)
n = 0; big = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r23u_canary.bin"
try:
    while (time.time() - T) / 60 < a.minutes and n < a.runs:
        arm = ("plain", "setting")[n % 2]; f = out.with_name(f"c{n}.json"); q = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "r23u_canary/canary.py"), str(f), str(big)], env = dict(os.environ, **({"GPU_PINNED_MIN_XFER_SIZE": "4194304"} if arm == "setting" else {})), stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, timeout = 600); d = json.loads(f.read_text()) if f.exists() else {}; r["runs"].append({"arm": arm, "rc": q.returncode, "tail": q.stdout[-700:] if q.returncode else "", **d}); print("RUN", n, arm, q.returncode, q.stdout[-600:], flush = True); save(); n += 1; time.sleep(3)
finally: big.unlink(missing_ok = True)
