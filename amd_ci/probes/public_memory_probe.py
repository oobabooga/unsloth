#!/usr/bin/env python3
"""Probe: where the answer to a question about a long chat is lost. base: before. head: after, evidence turns alone, and with --place the tree with place.diff. --plan REPO:FILE:EFFORT+..."""
import argparse, json, os, shutil, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--plan", required=True); ap.add_argument("--place", action="store_true"); ap.add_argument("--causes", action="store_true", help="head: main as it is, then the three changes")
    ap.add_argument("--data", default="longmemeval"); ap.add_argument("--seeds", default="1"); ap.add_argument("--ctx", default="8192"); ap.add_argument("--part", default="A"); ap.add_argument("--count", default="40"); ap.add_argument("--budget-min", default="45"); a = ap.parse_args(); tree = a.checkout.resolve(); arms = [("before", tree, "longmemeval")] if a.state == "base" else [("after", tree, "longmemeval"), ("evidence", tree, "evidence")]
    if a.data == "facts": arms = [(arms[0][0], tree, "facts")]
    if a.place and a.state == "head":
        w = a.out.resolve().parent / "tree_place"; shutil.copytree(tree, w, symlinks=True, ignore=shutil.ignore_patterns(".git", "node_modules")); subprocess.run(["git", "init", "-q"], cwd=w, check=True); subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / "place.diff")], cwd=w, check=True)
        assert "Behind the question, not behind the newest result" in (w / "studio/backend/core/inference/llama_cpp.py").read_text(encoding="utf-8"); arms.append(("place", w, "longmemeval"))
    extra = {}
    if a.causes:
        if a.state == "base": a.count = "3"   # only so that the run has a base side; the comparison is between the arms below
        else:
            arms = [("now", tree, "longmemeval")]
            for name, parts in (("words", "words"), ("front", "words front"), ("room", "words room"), ("all", "words room front")):
                w = a.out.resolve().parent / f"tree_{name}"; shutil.copytree(tree, w, symlinks=True, ignore=shutil.ignore_patterns(".git", "node_modules")); subprocess.run(["git", "init", "-q"], cwd=w, check=True)
                for part in parts.split(): subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / f"{part}.diff")], cwd=w, check=True)
                arms.append((name, w, "longmemeval"))
    speed = []
    if a.causes and a.state == "base":
        for device, backend in (("cpu", "sentence-transformers"), ("cpu", "auto"), ("auto", "auto")):
            home = a.out.resolve().parent / f"embedhome_{device}_{backend}"; home.mkdir(parents=True, exist_ok=True); env = dict(os.environ, STUDIO_BACKEND=str(tree / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE=device, RAG_EMBED_BACKEND=backend)
            env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); p = subprocess.run([sys.executable, str(HERE / "embed_time.py"), device, backend], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True); got = [x for x in p.stdout.splitlines() if x.startswith("EMBED")]; speed += got or [f"EMBED {device} {backend} failed: {p.stdout[-600:]}"]; print("\n".join(speed), flush=True)
    rows, setup, rcs, tail = [], [], [], ""
    for item, seed in [(i, k) for i in a.plan.split("+") for k in a.seeds.split(",")]:
        repo, file, effort = item.split(":")
        for name, t, data in arms:
            f = a.out.resolve().with_suffix(f".{name}.{repo.split('/')[-1]}.{seed}.rows.jsonl"); home = a.out.resolve().parent / f"qahome_{name}_{repo.split('/')[-1]}_{seed}"; home.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, STUDIO_BACKEND=str(t / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1", **extra.get(name, {}))
            env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); log = f.with_suffix(".log")
            cmd = [sys.executable, str(HERE / "public_memory.py"), "--arm", name, "--out", str(f), "--repo", repo, "--file", file, "--part", a.part, "--seed", seed, "--cells", f"{data}@{a.ctx}:0-{a.count}", "--budget-min", a.budget_min] + (["--effort", effort] if effort else [])
            with open(log, "w") as l: rcs.append(subprocess.run(cmd, env=env, stdout=l, stderr=subprocess.STDOUT).returncode)
            text = log.read_text(errors="replace"); print(text[-6000:]); setup += [f"{name}: {x[:300]}" for x in text.splitlines() if x.startswith(("LLAMA_CPP", "TREE", "LOADED", "FATAL", "BUDGET", "FINISHED"))]
            got = f.read_text(encoding="utf-8").splitlines() if f.exists() else []; rows += [{k: v for k, v in dict(json.loads(x), repo=repo).items() if k not in ("prompts", "archive", "evidence")} for x in got]
            if not got or rcs[-1]: tail += f"{name}: " + text[-3000:]
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "speed": speed, "setup": setup, "rows": rows, "tail": tail}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
