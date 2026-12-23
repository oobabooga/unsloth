#!/usr/bin/env python3
"""Probe: model-free checks (test suites, scripted traces, recorded runs) on THIS checkout. Uses no GPU. Observes only."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--modes", required=True)
a = ap.parse_args()
backend = a.checkout.resolve() / "studio" / "backend"
work = Path(os.environ.get("RUNNER_TEMP", a.out.resolve().parent)) / f"cpu_{a.state}"; shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
env = dict(os.environ, STUDIO_PYTHON=sys.executable, STUDIO_BACKEND=str(backend), STUDIO_SHA=a.state, PYTHONUNBUFFERED="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="")
p = subprocess.run([sys.executable, str(HERE / "cpu_checks.py"), *a.modes.split("+")], env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
print(p.stdout[-20000:])
keep = a.out.resolve().parent / f"files_{a.state}"
shutil.copytree(work / "out", keep, dirs_exist_ok=True)
rows = []
for f in sorted((work / "out").glob("replay_*.jsonl")): rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
a.out.write_text(json.dumps({"state": a.state, "rc": p.returncode, "tree": str(backend), "lines": [x[:600] for x in p.stdout.splitlines() if x.startswith(("GRID", "SUITES", "REPLAY", "FAILED", "ERROR", "CLAW", "BOUNDARY", "WALK")) or " passed" in x], "replay_rows": len(rows)}, indent=1), encoding="utf-8")
