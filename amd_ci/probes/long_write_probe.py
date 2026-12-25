#!/usr/bin/env python3
"""Probe: long files written in a small window by a real GGUF, on THIS checkout's Studio server, scored by hidden checks. Observes only."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--repo", required=True); ap.add_argument("--file", required=True); ap.add_argument("--ctx", default="4096"); ap.add_argument("--effort", default="high"); ap.add_argument("--think", default="on"); ap.add_argument("--limit", default="900")
    ap.add_argument("--seeds", default="1"); ap.add_argument("--head-seeds", default=""); ap.add_argument("--tasks", default="words,grids,ledger"); ap.add_argument("--arms", default="stack="); ap.add_argument("--base", default="1"); ap.add_argument("--base-patch", default="")
    a = ap.parse_args(); backend = a.checkout.resolve() / "studio" / "backend"
    if a.base_patch and a.state == "base":
        import shutil
        t = a.out.resolve().parent / "old" / "base"; shutil.rmtree(t, ignore_errors=True); shutil.copytree(backend, t / "studio" / "backend", symlinks=True); backend = t / "studio" / "backend"
        print(subprocess.run(["patch", "-p1", "-i", str(HERE / a.base_patch)], cwd=t, capture_output=True, text=True, check=True).stdout[-900:])
    if a.state == "head" and a.head_seeds: a.seeds = a.head_seeds
    runs, setup, rcs = [], [], [0]
    if a.state == "base": arms = [("main", "")] if a.base == "1" else []
    else: arms = [tuple(x.split("=")) for x in a.arms.split("/")]
    for seed in a.seeds.split(","):
        for task in a.tasks.split(","):
            for arm, x in arms:
                res = a.out.resolve().with_suffix(f".{arm}_{task.replace(chr(64), "")}_{seed}.json"); home = a.out.resolve().parent / f"home_{arm}_{task.replace(chr(64), "")}_{seed}"; home.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, UNSLOTH_X=x.replace("+", ","), STUDIO_BACKEND=str(backend), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
                env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
                with open(str(res) + ".log", "w") as log: rcs.append(subprocess.run([sys.executable, str(HERE / "real_task.py"), "--arm", arm, "--task", task, "--repo", a.repo, "--file", a.file, "--ctx", a.ctx, "--effort", a.effort, "--think", a.think, "--limit", a.limit, "--seed", seed, "--out", str(res)], env=env, stdout=log, stderr=subprocess.STDOUT).returncode)
                text = Path(str(res) + ".log").read_text(errors="replace"); keep = [l[:600] for l in text.splitlines() if l.startswith(("LLAMA_CPP", "TREE", "LOADED", "SAMPLING", "LEG", "RUN", "SCORE"))]; print("\n".join(keep if res.exists() else [text[-3000:]]), flush=True); setup += [l[:300] for l in keep if l.startswith(("TREE", "LOADED"))][:2]
                if res.exists(): runs += json.loads(res.read_text())["runs"]
                a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "setup": setup[:6], "skipped": not arms, "runs": runs}, indent=1, ensure_ascii=False), encoding="utf-8")
    if not arms: a.out.write_text(json.dumps({"state": a.state, "rc": 0, "setup": [], "skipped": True, "runs": []}))
    return 0
if __name__ == "__main__": sys.exit(main())
