#!/usr/bin/env python3
"""Probe: the embedder's speed on this CPU by batch size and thread count."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(); log = a.out.resolve().with_suffix(".ebatch.log"); home = a.out.resolve().parent / f"ehome_{a.state}"; home.mkdir(parents=True, exist_ok=True); runs = []
    env = dict(os.environ, STUDIO_BACKEND=str(a.checkout.resolve() / "studio" / "backend"), UNSLOTH_STUDIO_HOME=str(home), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
    with open(log, "w") as f: 
        try: rc = subprocess.run([sys.executable, str(HERE / "ebatch_one.py")], env=env, stdout=f, stderr=subprocess.STDOUT, timeout=1500).returncode
        except subprocess.TimeoutExpired: rc = 124
    text = log.read_text(errors="replace"); print(text[-9000:], flush=True); runs.append(dict(when="ebatch", key="0", seed="1", ok=rc == 0 and "DONE" in text, rc=rc))
    a.out.write_text(json.dumps(dict(state=a.state, rc=0, setup=[x for x in text.splitlines() if x.startswith("TREE")][:1], runs=runs), indent=1)); return 0
if __name__ == "__main__": sys.exit(main())
