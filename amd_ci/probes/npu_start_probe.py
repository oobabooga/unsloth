"""Probe: how long do a runtime start and model loads take on this checkout? Observes only."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--state", required = True)
ap.add_argument("--checkout", required = True, type = Path)
ap.add_argument("--out", required = True, type = Path)
args = ap.parse_args()
# Spread over the poll periods, the same for every arm.
DELAYS = "0,0.07,0.15,0.22,0.31,0.38,0.46,0.55,0.63,0.74"
arms = ["checks", "nochecks"] if args.state == "base" else ["checks"]
obs = {"state": args.state, "arms": {a: {"start_ms": [], "load_ms": [], "after_ready_ms": [], "host_rss_mb": []} for a in arms}, "errors": []}
with tempfile.TemporaryDirectory(ignore_cleanup_errors = True) as tmp:
    env = {**os.environ, "UNSLOTH_STUDIO_HOME": str(Path(tmp) / "home"), "HOME": tmp, "USERPROFILE": tmp}
    Path(env["UNSLOTH_STUDIO_HOME"]).mkdir()
    for i in range(9):
        for arm in arms:
            p = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("npu_start_sample.py")), str(args.checkout), arm, tmp, DELAYS],
                capture_output = True, text = True, encoding = "utf-8", errors = "replace", env = env, timeout = 300,
            )
            line = next((l for l in p.stdout.splitlines() if l.startswith("SAMPLE ")), None)
            got = json.loads(line[7:]) if line else {"error": (p.stderr or p.stdout)[-600:]}
            if "error" in got:
                obs["errors"].append(f"{arm}: {got['error']}")
                continue
            if i == 0:
                continue  # warms the disk cache
            for k in ("load_ms", "after_ready_ms"):
                obs["arms"][arm][k] += got[k]
            for k in ("start_ms", "host_rss_mb"):
                obs["arms"][arm][k].append(got[k])
args.out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8")
