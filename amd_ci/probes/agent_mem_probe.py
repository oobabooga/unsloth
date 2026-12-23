#!/usr/bin/env python3
"""Probe: the always-on agent with a real model in a small window, on THIS checkout with a real GGUF. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--ctx", default="4096"); ap.add_argument("--limit", default="300"); ap.add_argument("--seeds", default="1"); ap.add_argument("--part", required=True); ap.add_argument("--budget", default="4200")
    a = ap.parse_args(); backend = a.checkout.resolve() / "studio" / "backend"; runs, setup, rcs = [], [], []
    jobs = [(x.split(":")[0], (x.split(":") + [a.ctx])[1], seed) for seed in a.seeds.split(",") for x in a.part.split(",")]
    for part, ctx, seed in jobs:
        res = a.out.resolve().with_suffix(f".mem_{part}_{ctx}_{seed}.json"); home = a.out.resolve().parent / f"realhome_{a.state}_{part}_{ctx}_{seed}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
        env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
        with open(str(res) + ".log", "w") as log: rcs.append(subprocess.run([sys.executable, str(HERE / "agent_mem.py"), "--arm", a.state, "--repo", a.repo, "--file", a.file, "--ctx", ctx, "--limit", a.limit, "--part", part, "--budget", a.budget, "--seed", seed, "--out", str(res)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode)
        text = Path(str(res) + ".log").read_text(errors="replace"); print("\n".join(x[:700] for x in text.splitlines() if x.startswith(("TURN","SUMMARY","RES","Traceback","FINISHED","NOTICE")))[-14000:]); setup += [x[:400] for x in text.splitlines() if x.startswith(("LLAMA_CPP", "TREE", "LOADED", "SUMMARY", "FINISHED"))]
        if res.exists(): runs += [dict(r, seed=seed, when=f"{part} {ctx}: {r['when']}") for r in json.loads(res.read_text())["results"]]
        import shutil; shutil.rmtree(home, ignore_errors=True)
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "setup": setup, "runs": runs}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
