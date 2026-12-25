#!/usr/bin/env python3
"""Diagnostic: first training step on Windows + gfx1151 with empty kernel caches, unsloth-zoo main against the faster tracing branch
(cst_strix.py brings both source trees and runs both arms in turn). Head state only; the others record `_skipped`. JSON via --out."""
import argparse, json, os, subprocess, sys
from pathlib import Path
a = argparse.ArgumentParser(); a.add_argument("--state", default = ""); a.add_argument("--checkout", default = ""); a.add_argument("--out", required = True); a, rest = a.parse_known_args()
out = Path(a.out); out.parent.mkdir(parents = True, exist_ok = True); obs = {"state": a.state}
if "head" not in (a.state or out.stem).lower(): obs["_skipped"] = ["training"]
else:
    here = Path(__file__).resolve().parent; log = out.parent / "cst_fast.txt"; work = Path(os.environ.get("AMD_CI_WORK") or os.environ["RUNNER_TEMP"]) / "cst"
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONSAFEPATH")}
    with open(log, "w", encoding = "utf-8") as f: rc = subprocess.run([sys.executable, "-X", "utf8", "-u", str(here / "cst_strix.py"), str(work)], stdout = f, stderr = subprocess.STDOUT, env = env).returncode
    text = log.read_text(encoding = "utf-8", errors = "replace").splitlines(); obs.update(rc = rc, cpus = os.cpu_count(), lines = [x[:3000] for x in text if x.startswith(("[", "CELL", "DIFF", "DTXT", "CPUS", "PYTHON", "ALLDONE", "FIRST"))], tail = text[-40:])
    for p in work.glob("splt_*.json"): (out.parent / p.name).write_bytes(p.read_bytes()[:6000000])
    import gzip
    for p in work.glob("*.tl"): (out.parent / (p.name + ".gz")).write_bytes(gzip.compress(p.read_bytes()))
    for p in work.glob("*.log"): (out.parent / p.name).write_bytes(p.read_bytes()[-3000000:])
out.write_text(json.dumps(obs, indent = 1), encoding = "utf-8"); print("CST probe done", obs.get("rc"))
