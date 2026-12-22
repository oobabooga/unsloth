#!/usr/bin/env python3
"""Probe: import cost of the first image / video load, fresh processes, CPU only. Observes only."""
import argparse, json, shutil, subprocess, sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--out", required = True); p.add_argument("--checkout"); p.add_argument("--state"); a, _ = p.parse_known_args()
if a.state != "head": Path(a.out).write_text(json.dumps({"rc": 0, "skipped": True})); sys.exit(0)
d = Path(a.out).resolve().parent / "cold_seq"
q = subprocess.run([sys.executable, "-u", str(Path(__file__).with_name("cold_seq") / "seqrun.py"), str(Path(a.checkout) / "studio/backend"), str(d), "3"], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, encoding = "utf-8", errors = "replace", timeout = 3600)
print(q.stdout[-60000:]); shutil.rmtree(d / "sidecar", ignore_errors = True)
Path(a.out).write_text(json.dumps({"rc": q.returncode, "done": "SEQ_DONE" in q.stdout, "sum": [l for l in q.stdout.splitlines() if l.startswith("SUM ")], "tail": q.stdout[-1500:]}, indent = 1), encoding = "utf-8")
