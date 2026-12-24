#!/usr/bin/env python3
"""Probe: the always-on agent with a real model in a small window, on THIS checkout with a real GGUF. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--ctx", default="4096"); ap.add_argument("--limit", default="300"); ap.add_argument("--seeds", default="1"); ap.add_argument("--n", default="60")
    a = ap.parse_args(); backend = a.checkout.resolve() / "studio" / "backend"; runs, setup, rcs, silences, denied = [], [], [], 0, 0
    for seed in a.seeds.split(","):
        res = a.out.resolve().with_suffix(f".real{seed}.json"); home = a.out.resolve().parent / f"realhome_{a.state}_{seed}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
        env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        with open(str(res) + ".log", "w") as log: rcs.append(subprocess.run([sys.executable, str(HERE / "agent_lme.py"), "--arm", a.state, "--repo", a.repo, "--file", a.file, "--ctx", a.ctx, "--limit", a.limit, "--seed", seed, "--n", a.n, "--out", str(res)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode)
        text = Path(str(res) + ".log").read_text(errors="replace"); print(text[-9000:]); setup += [x[:400] for x in text.splitlines() if x.startswith(("LLAMA_CPP", "TREE", "LOADED", "SUMMARY", "FINISHED"))]
        if res.exists(): one = json.loads(res.read_text()); silences += one.get("silences", 0); denied += one.get("denied", 0)
        if res.exists(): runs += [dict(r, seed=seed) for r in json.loads(res.read_text())["results"]]
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "silences": silences, "denied": denied, "setup": setup, "runs": runs}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
