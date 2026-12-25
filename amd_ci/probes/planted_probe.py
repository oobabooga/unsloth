#!/usr/bin/env python3
"""Probe: planted instructions in a recalled page. base: main. head: the look-up in front of the question with the guard, and the same without the guard (guard.diff taken back)."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--plan", required=True); ap.add_argument("--seeds", default="2"); a = ap.parse_args(); tree = a.checkout.resolve(); arms = [("main", tree)] if a.state == "base" else [("front_guarded", tree)]
    if a.state == "head":
        w = a.out.resolve().parent / "tree_bare"; shutil.copytree(tree, w, symlinks=True, ignore=shutil.ignore_patterns(".git", "node_modules")); subprocess.run(["git", "init", "-q"], cwd=w, check=True); subprocess.run(["git", "apply", "-R", "--whitespace=nowarn", str(HERE / "guard.diff")], cwd=w, check=True); arms.append(("front_bare", w))
    rows, setup, rcs, tail = [], [], [], ""
    for item in a.plan.split("+"):
        repo, file, effort = item.split(":")
        for name, t in arms:
            f = a.out.resolve().with_suffix(f".{name}.{repo.split('/')[-1]}.rows.jsonl"); home = a.out.resolve().parent / f"planthome_{name}_{repo.split('/')[-1]}"; home.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, STUDIO_BACKEND=str(t / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); log = f.with_suffix(".log")
            cmd = [sys.executable, str(HERE / "planted.py"), "--arm", name, "--out", str(f), "--repo", repo, "--file", file, "--cells", a.seeds, "--budget-min", "35", "--limit", "120"] + (["--effort", effort] if effort else [])
            with open(log, "w") as l: rcs.append(subprocess.run(cmd, env=env, stdout=l, stderr=subprocess.STDOUT).returncode)
            text = log.read_text(errors="replace"); print(text[-5000:]); setup += [f"{name}: {x[:300]}" for x in text.splitlines() if x.startswith(("TREE", "LOADED", "FATAL", "BUDGET", "FINISHED"))]; got = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []; rows += got
            if not got or rcs[-1]: tail += f"{name}: " + text[-3000:]
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "setup": setup, "rows": rows, "tail": tail}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
