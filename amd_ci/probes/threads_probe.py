#!/usr/bin/env python3
"""Probe: speed of the document embedder on the CPU by the size of its thread pool. The base state only reports."""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); a = ap.parse_args()
if a.state == "base": a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": [], "setup": ["skipped"]})); sys.exit(0)
work = a.out.resolve().parent / "thr"; work.mkdir(parents=True, exist_ok=True); rows = []
base = dict(os.environ, PYTHONUNBUFFERED="1", P0_TMP=str(work)); base.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(work))) / "hf"))
import shutil
root = a.checkout.resolve(); TREES = {"both": root}
for name, diff in (("threads", "blas.diff"), ("main", "both.diff")):
    d = work / name; shutil.rmtree(d, ignore_errors=True); d.mkdir(); (d / "unsloth").mkdir()
    shutil.copytree(root / "studio/backend", d / "studio/backend", symlinks=True); shutil.copy(root / "unsloth/_windows_without_scipy.py", d / "unsloth"); subprocess.run(["git", "init", "-q", str(d)])
    p = subprocess.run(["git", "-C", str(d), "apply", "-R", "-v", str(HERE / diff)], capture_output=True, text=True); print(name, p.returncode, p.stderr[-300:], flush=True); assert p.returncode == 0
    TREES[name] = d
has = lambda t, x: x in (TREES[t] / "studio/backend/core/rag/embeddings.py").read_text(encoding="utf-8")
assert has("both", "one_blas_thread") and not has("threads", "one_blas_thread") and has("threads", "fit_torch_to_physical_cores") and not has("main", "fit_torch_to_physical_cores")
def run(label, model, timeout=1500):
    try: t = subprocess.run([sys.executable, str(HERE / "threads_run.py"), str(TREES[label] / "studio/backend"), label], env={**base, "MODEL": model}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", timeout=timeout).stdout
    except subprocess.TimeoutExpired as e: t = "TIMEOUT " + str(e.stdout)[-600:]
    got = [x + " # " + model for x in t.splitlines() if x.startswith(("RUN", "THR", "INFO", "BLAS", "SAME"))] or ["FAILED " + label + " " + model + " " + t[-900:]]; rows.extend(got); print("\n".join(got), flush=True); a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": rows, "setup": []}))
MODELS = ["BAAI/bge-small-en-v1.5", "sentence-transformers/all-MiniLM-L6-v2", "unsloth/embeddinggemma-300m", "Qwen/Qwen3-Embedding-0.6B"]
for m in MODELS: run("main", m)  # also downloads
for rep in range(4):
    for m in MODELS[: 4 if rep < 2 else 2]:
        for t in [["main", "threads", "both"], ["both", "main", "threads"], ["threads", "both", "main"], ["both", "threads", "main"]][rep]: run(t, m)
