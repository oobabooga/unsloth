#!/usr/bin/env python3
"""Probe: speed and vectors of the CPU embedder on THIS checkout; each state runs twice, taking turns is not possible, so the second run shows the noise."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); a = ap.parse_args()
runs, setup = [], []
for k in (1, 2):
    home = a.out.resolve().parent / f"embhome_{a.state}_{k}"; home.mkdir(parents=True, exist_ok=True); out = home / "res.json"
    env = dict(os.environ, STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), UNSLOTH_STUDIO_HOME=str(home), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
    env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    p = subprocess.run([sys.executable, str(HERE / "embed_speed.py"), str(out)], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); print(p.stdout[-6000:], flush=True)
    setup += [x[:400] for x in p.stdout.splitlines() if x.startswith(("TREE", "ROUTED", "SPEED"))]; runs.append(json.loads(out.read_text()) if out.exists() else {"error": p.stdout[-1500:]})
a.out.write_text(json.dumps({"state": a.state, "rc": max(0 if "runs" in r else 1 for r in runs), "setup": setup, "runs": runs}))
