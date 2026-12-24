#!/usr/bin/env python3
"""Probe: one open-ended request, sent and continued as the app does, on THIS checkout's Studio server with a real GGUF. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--ctx", default="4096"); ap.add_argument("--effort", default="xhigh"); ap.add_argument("--limit", default="1500"); ap.add_argument("--seeds", default="1")
    a = ap.parse_args(); backend = a.checkout.resolve() / "studio" / "backend"; runs, setup, rcs = [], [], []
    for seed in a.seeds.split(","):
        res = a.out.resolve().with_suffix(f".real{seed}.json"); home = a.out.resolve().parent / f"realhome_{a.state}_{seed}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
        env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        with open(str(res) + ".log", "w") as log: rcs.append(subprocess.run([sys.executable, str(HERE / "real_task.py"), "--arm", a.state, "--repo", a.repo, "--file", a.file, "--ctx", a.ctx, "--effort", a.effort, "--limit", a.limit, "--seed", seed, "--out", str(res)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode)
        text = Path(str(res) + ".log").read_text(errors="replace"); print(text[-9000:]); setup += [x[:400] for x in text.splitlines() if x.startswith(("LLAMA_CPP", "TREE", "LOADED", "LEG", "RUN"))]
        if res.exists(): runs += json.loads(res.read_text())["runs"]
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "setup": setup, "runs": runs}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
