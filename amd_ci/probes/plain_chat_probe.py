#!/usr/bin/env python3
"""Probe: an ordinary saved chat with 30 short messages, a compaction, questions after it, and a task whose pages do not fit."""
import argparse, json, os, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path); ap.add_argument("--plan", required=True); ap.add_argument("--seeds", default="1,2,3"); ap.add_argument("--ctx", default="8192"); ap.add_argument("--chat", default=""); ap.add_argument("--limit", default="120"); a = ap.parse_args(); tree = a.checkout.resolve()
    if a.state == "head":
        r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / "head.diff")], cwd=tree, capture_output=True, text=True); print("APPLIED", r.returncode, r.stderr[:400], flush=True)
        if r.returncode: raise SystemExit("head.diff did not apply")
    rows, setup, rcs, tail = [], [], [], ""
    for item in a.plan.split("+"):
        repo, file = item.split(":")
        for ctx in a.ctx.split(","):
            for seed in a.seeds.split(","):
                name = repo.split("/")[-1]; f = a.out.resolve().with_suffix(f".{name}.{ctx}.{seed}.rows.jsonl"); home = a.out.resolve().parent / f"home_{a.state}_{name}_{ctx}_{seed}"; home.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, STUDIO_BACKEND=str(tree / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
                log = f.with_suffix(".log")
                with open(log, "w") as l: rcs.append(subprocess.run([sys.executable, str(HERE / "plain_chat.py"), "--arm", a.state, "--out", str(f), "--repo", repo, "--file", file, "--ctx", ctx, "--seed", seed, "--limit", a.limit, "--chat", a.chat], env=env, stdout=l, stderr=subprocess.STDOUT).returncode)
                text = log.read_text(errors="replace"); print("\n".join(x[:500] for x in text.splitlines() if x.startswith(("ROW", "FATAL", "BUDGET", "Traceback")))[-9000:], flush=True); setup += [f"{x[:300]}" for x in text.splitlines() if x.startswith(("LLAMA_CPP", "TREE", "LOADED", "FATAL", "BUDGET", "FINISHED", "SAMPLING"))]
                got = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []; rows += [{k: v for k, v in dict(x, repo=repo).items() if k != "prompt"} for x in got]
                if not got or rcs[-1]: tail += f"{name} {ctx} {seed}: " + text[-3000:]
    a.out.write_text(json.dumps({"state": a.state, "rc": max(rcs), "setup": setup, "rows": rows, "tail": tail}, indent=1, ensure_ascii=False), encoding="utf-8"); return 0
if __name__ == "__main__": sys.exit(main())
