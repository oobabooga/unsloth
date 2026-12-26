#!/usr/bin/env python3
"""Probe: public benchmark questions through THIS checkout's Studio server. State base = before, head = after; --extra NAME=SHA,... runs more commits of the public main after the head."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--extra", default=""); ap.add_argument("--aa", action="store_true")
    a, rest = ap.parse_known_args(); trees = [("before" if a.state == "base" else "after", a.checkout.resolve())]
    if a.aa and a.state == "base": trees.append(("before_again", a.checkout.resolve()))
    for item in filter(None, a.extra.split(",")) if a.state == "head" else ():
        name, sha = item.split("="); w = a.out.resolve().parent / f"tree_{name}"
        subprocess.run(["git", "init", "-q", str(w)], check=True); subprocess.run(["git", "-C", str(w), "fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", sha], check=True); subprocess.run(["git", "-C", str(w), "checkout", "-q", "FETCH_HEAD"], check=True)
        trees.append((name, w))
    rows, setup, rcs, tail = [], [], [], ""
    for name, tree in trees:
        f = a.out.resolve().with_suffix(f".{name}.rows.jsonl"); home = a.out.resolve().parent / f"qahome_{name}"; home.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, STUDIO_BACKEND=str(tree / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1")
        env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); log = f.with_suffix(".log")
        with open(log, "w") as l: rcs.append(subprocess.run([sys.executable, str(HERE / "public_qa.py"), "--arm", name, "--out", str(f), *rest], env=env, stdout=l, stderr=subprocess.STDOUT).returncode)
        text = log.read_text(errors="replace"); print(text[-12000:]); setup += [f"{name}: {x[:300]}" for x in text.splitlines() if x.startswith(("LLAMA_CPP", "TREE", "LOADED", "FATAL", "BUDGET", "FINISHED"))]
        got = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []; rows += got
        if not got or rcs[-1]: tail += f"{name}: " + text[-3000:]
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "setup": setup, "rows": rows, "tail": tail}, indent=1, ensure_ascii=False), encoding="utf-8")
    return 0
if __name__ == "__main__": sys.exit(main())
