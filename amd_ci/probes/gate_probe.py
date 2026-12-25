#!/usr/bin/env python3
"""Probe: the offline search for a good enough match (gate.py), without a chat model. Only the base state runs."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(); out = Path(a.out).resolve(); rows, setup = [], []
if a.state == "base":
    w = out.parent / "gate_work"; w.mkdir(parents=True, exist_ok=True); env = dict(os.environ, STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(w))) / "hf"))
    p = subprocess.run([sys.executable, str(HERE / "gate.py")], env=env, cwd=w, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace"); print(p.stdout[-4000:], flush=True); setup = [f"rc {p.returncode}", *p.stdout.splitlines()[-3:]]; f = w / "out" / "gate.json"; rows = json.loads(f.read_text()) if f.exists() else []
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows)), encoding="utf-8")
