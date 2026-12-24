#!/usr/bin/env python3
"""Probe: a scripted llama-server with random cut replies on THIS checkout; every request and event is recorded. No GPU."""
import argparse, concurrent.futures as cf, json, lzma, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--n", type=int, default=60); ap.add_argument("--shards", type=int, default=6); ap.add_argument("--calls", default=""); ap.add_argument("--tests", default=""); ap.add_argument("--base-patch", default="")
a = ap.parse_args(); tree = a.checkout.resolve(); keep = a.out.resolve().parent / f"files_{a.state}"; keep.mkdir(parents=True, exist_ok=True)
work = Path(os.environ.get("RUNNER_TEMP", a.out.resolve().parent)) / f"f1_{a.state}"; shutil.rmtree(work, ignore_errors=True); (work / "home").mkdir(parents=True)
if a.base_patch and a.state == "base":
    shutil.copytree(tree / "studio" / "backend", work / "tree" / "studio" / "backend", symlinks=True); tree = work / "tree"
    print(subprocess.run(["patch", "-p1", "-i", str(HERE / a.base_patch)], cwd=tree, capture_output=True, text=True, check=True).stdout[-1500:])
env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", UNSLOTH_STUDIO_HOME=str(work / "home"), HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", CALLS=a.calls)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pytest"]); lines = []
def run(k):
    o = work / f"{k}.jsonl"; p = subprocess.run([sys.executable, str(HERE / "f1_fuzz.py"), str(tree), str(o), str(a.n), str(k * 100000)], env=env, capture_output=True, text=True)
    return f"FUZZ {k} rc {p.returncode} {o.read_text().count(chr(10)) if o.exists() else 0} runs {(p.stdout + p.stderr)[-600:] if p.returncode else ''}"
def test(t):
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/{t}"], cwd=tree / "studio" / "backend", env=env, capture_output=True, text=True)
    (keep / f"{t}.txt").write_text(p.stdout + p.stderr); return "\n".join(f"{t}: {l[:300]}" for l in p.stdout.splitlines() if " passed" in l or " failed" in l or l.startswith(("FAILED", "ERROR")))
with cf.ThreadPoolExecutor(8) as ex:
    fs = [ex.submit(run, k) for k in range(a.shards)] + [ex.submit(test, t) for t in filter(None, a.tests.split("+"))]
    for f in fs: lines.append(f.result()); print(lines[-1], flush=True)
with lzma.open(keep / "runs.jsonl.xz", "wt") as f:
    for k in range(a.shards):
        if (work / f"{k}.jsonl").exists(): f.write((work / f"{k}.jsonl").read_text())
a.out.write_text(json.dumps({"state": a.state, "lines": "\n".join(lines).split("\n")}, indent=1))
