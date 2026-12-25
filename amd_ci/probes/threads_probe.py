#!/usr/bin/env python3
"""Probe: speed of the document embedder on the CPU by the size of its thread pool. The base state only reports."""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); a = ap.parse_args()
if a.state == "base": a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": [], "setup": ["skipped"]})); sys.exit(0)
work = a.out.resolve().parent / "thr"; work.mkdir(parents=True, exist_ok=True); rows = []
base = dict(os.environ, PYTHONUNBUFFERED="1", P0_TMP=str(work)); base.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(work))) / "hf"))
def run(label, **extra):
    try: t = subprocess.run([sys.executable, str(HERE / "threads_run.py"), str(a.checkout.resolve() / "studio/backend"), label], env={**base, **extra}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=600).stdout
    except subprocess.TimeoutExpired as e: t = "TIMEOUT " + str(e.stdout)[-600:]
    got = [x for x in t.splitlines() if x.startswith(("RUN", "THR", "INFO"))] or ["FAILED " + label + " " + t[-900:]]; rows.extend(got); print("\n".join(got), flush=True); a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": rows, "setup": []}))
run("prefetch", SHOW="1")
if any(x.startswith("FAILED") for x in rows): sys.exit(0)
base.pop("OMP_NUM_THREADS", None); V = {"tree": {}, "omp16": dict(OMP_NUM_THREADS="16"), "omp16_blas1": dict(OMP_NUM_THREADS="16", OPENBLAS_NUM_THREADS="1"), "omp16_blas4": dict(OMP_NUM_THREADS="16", OPENBLAS_NUM_THREADS="4"), "omp8_blas1": dict(OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="1"), "omp16_passive": dict(OMP_NUM_THREADS="16", OMP_WAIT_POLICY="PASSIVE"), "omp16_blas1_passive": dict(OMP_NUM_THREADS="16", OPENBLAS_NUM_THREADS="1", OMP_WAIT_POLICY="PASSIVE")}
for rep in range(4):
    for k in list(V)[:: 1 if rep % 2 == 0 else -1]: run(k, **V[k])
