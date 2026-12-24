#!/usr/bin/env python3
"""Probe: answers and thoughts longer than the window, on THIS checkout's Studio server. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--rest", default="")
    a = ap.parse_args(); backend = a.checkout.resolve() / "studio" / "backend"; res = a.out.resolve().with_suffix(".talk.json"); home = a.out.resolve().parent / f"home_{a.state}"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
    env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); log = Path(str(res) + ".log")
    with open(log, "w") as f: rc = subprocess.run([sys.executable, str(HERE / "talk_long.py"), "--arm", "main" if a.state == "base" else "part2", "--out", str(res)] + a.rest.split(), env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    text = log.read_text(errors="replace"); lines = [l[:700] for l in text.splitlines() if l.startswith(("LLAMA_CPP", "TREE", "LOADED", "RUN", "DONE"))]; print("\n".join(lines if res.exists() else [text[-3000:]]))
    a.out.write_text(json.dumps({"state": a.state, "rc": rc, "done": "DONE" in lines, "setup": [l for l in lines if l.startswith(("TREE", "LOADED"))][:3], "runs": json.loads(res.read_text())["runs"] if res.exists() else []}, ensure_ascii=False), encoding="utf-8"); return 0
if __name__ == "__main__": sys.exit(main())
