#!/usr/bin/env python3
"""Probe: speed of the document embedder on the CPU by the size of its thread pool. The base state only reports."""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); a = ap.parse_args()
if a.state == "base": a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": [], "setup": ["skipped"]})); sys.exit(0)
work = a.out.resolve().parent / "thr"; work.mkdir(parents=True, exist_ok=True); rows = []
base = dict(os.environ, PYTHONUNBUFFERED="1", P0_TMP=str(work)); base.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(work))) / "hf"))
if subprocess.run([sys.executable, "-c", "import sklearn"], capture_output=True, env=base).returncode:  # this job's environment has the package without what it needs
    lib = work / "lib"; need = ["--target", str(lib), "--no-deps", "scikit-learn", "scipy", "joblib", "threadpoolctl"]
    for tool in (["uv", "pip", "install", "--python", sys.executable], [sys.executable, "-m", "pip", "install"], [sys.executable, "-m", "uv", "pip", "install"]):
        try: r = subprocess.run([*tool, *need], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        except OSError: continue
        print(tool[:3], r.returncode, r.stdout[-300:], flush=True)
        if r.returncode == 0: break
    base["PYTHONPATH"] = str(lib) + os.pathsep + base.get("PYTHONPATH", "")
def run(label, **extra):
    try: t = subprocess.run([sys.executable, str(HERE / "threads_run.py"), str(a.checkout.resolve() / "studio/backend"), label], env={**base, **extra}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=600).stdout
    except subprocess.TimeoutExpired as e: t = "TIMEOUT " + str(e.stdout)[-600:]
    got = [x for x in t.splitlines() if x.startswith(("RUN", "THR", "INFO"))] or ["FAILED " + label + " " + t[-900:]]; rows.extend(got); print("\n".join(got), flush=True); a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": rows, "setup": []}))
run("prefetch", SHOW="1")
for rep in range(3):
    run("default")
    for n in (31, 24, 20, 16, 12, 8, 4)[:: 1 if rep % 2 == 0 else -1]: run(f"omp{n}", OMP_NUM_THREADS=str(n))
    run("default")
    if rep < 2: run("passive", OMP_WAIT_POLICY="PASSIVE"); run("blas1", OPENBLAS_NUM_THREADS="1")
