#!/usr/bin/env python3
"""Probe: replies cut before a word and continued on THIS checkout, with real transformers models."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--repos", required=True); a = ap.parse_args()
home = a.out.resolve().parent / f"conthome_{a.state}"; home.mkdir(parents=True, exist_ok=True); out = home / "res.json"
env = dict(os.environ, STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
get = "import sys, time\nfrom huggingface_hub import snapshot_download as d\nfor r in sys.argv[1].split(','):\n    for k in range(6):\n        try: d(r, ignore_patterns=['*.bin', '*.pth', 'original/*']); print('GOT', r, flush=True); break\n        except Exception as e: print('RETRY', r, repr(e)[:200], flush=True); time.sleep(20)\n"
subprocess.run([sys.executable, "-c", get, a.repos], env=env)  # a slow download is not what is tested
p = subprocess.run([sys.executable, str(HERE / "continue_reply.py"), str(out), a.repos], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); print(p.stdout[-9000:], flush=True)
rows = [json.loads(x[4:]) for x in p.stdout.splitlines() if x.startswith("ROW ")]
a.out.write_text(json.dumps({"state": a.state, "rc": p.returncode, "setup": [x[:300] for x in p.stdout.splitlines() if x.startswith(("TREE", "LOADED", "FATAL"))], "rows": rows}, ensure_ascii=False))
