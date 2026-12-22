#!/usr/bin/env python3
"""Studio's RDNA int8 kernels with torchao's rounding against torchao itself on real layers; head only."""
import argparse, json, subprocess, sys
from pathlib import Path
ap = argparse.ArgumentParser()
for n in ("state", "checkout", "out"):
    ap.add_argument("--" + n, required = True)
a, _ = ap.parse_known_args()
out = Path(a.out).resolve(); obs = {"state": a.state}
if a.state != "base":
    j = out.parent / "ao.json"
    r = subprocess.run([sys.executable, "-u", str(Path(__file__).resolve().parent / "aocheck.py"), str(Path(a.checkout).resolve() / "studio" / "backend"), str(j)], capture_output = True, text = True, timeout = 3000)
    print(r.stdout[-9000:], r.stderr[-3000:], flush = True)
    obs.update(rc = r.returncode, tail = (r.stdout + r.stderr)[-3000:], res = json.loads(j.read_text()) if j.exists() else None)
out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
