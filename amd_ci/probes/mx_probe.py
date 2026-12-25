#!/usr/bin/env python3
"""Probe: one-line faults in some modules of Studio, each against the tests that run the line. Uses no GPU."""
import argparse, json, os, pathlib, shutil, subprocess, sys
HERE = pathlib.Path(__file__).resolve().parent; ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=pathlib.Path); ap.add_argument("--out", required=True, type=pathlib.Path)
ap.add_argument("--jobs", default="14"); ap.add_argument("--step", default="1"); ap.add_argument("--tests", default=""); a = ap.parse_args()
if a.state == "base": a.out.write_text(json.dumps(dict(state="base", rc=0))); sys.exit(0)
B = a.checkout.resolve() / "studio/backend"; O = a.out.resolve().parent / "mx"; shutil.rmtree(O, ignore_errors=True); O.mkdir(parents=True); H = O / "home"; H.mkdir()
env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST")}
env.update(MX_OUT=str(O), MX_LINES=str(HERE / "mx_lines.json"), MX_JOBS=a.jobs, MX_STEP=a.step, PYTHONPATH=str(HERE), CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1", UNSLOTH_STUDIO_HOME=str(H))
p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "mx_plugin", *(f"tests/{t}" for t in a.tests.split(","))], cwd=B, env=env, text=True, capture_output=True, errors="replace")
print(p.stdout[-6000:], p.stderr[-3000:], flush=True); f = O / "matrix.json"; ok = f.exists()
if ok: shutil.copy(f, a.out.parent / "matrix.json")
for x in O.glob("m_*"): x.unlink()
a.out.write_text(json.dumps(dict(state="head", rc=0 if ok else 1, said=p.stdout[-1500:])))
