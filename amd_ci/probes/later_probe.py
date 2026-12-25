#!/usr/bin/env python3
"""Probe: does a model know what a compaction took out, in later turns that fit? The base state is main; the head state is only run with --head 1."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--ctx", default="8192,32768"); ap.add_argument("--seeds", default="1"); ap.add_argument("--head", type=int, default=0); ap.add_argument("--budget-min", type=float, default=160)
a = ap.parse_args(); out = Path(a.out).resolve(); rows, setup, T0 = [], [], time.time(); items = [(m, s) for m in a.plan.split("+") for s in a.seeds.split(",")] if a.state == "base" or a.head else []
for i, (item, seed) in enumerate(items):
    repo, file, _ = item.split(":"); f = out.with_suffix(f".{repo.split('/')[-1]}.{seed}.rows.jsonl"); home = out.parent / f"later_{a.state}_{i}"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); left = (a.budget_min - (time.time() - T0) / 60) / (len(items) - i) * 1.5
    p = subprocess.run([sys.executable, str(HERE / "later.py"), "--repo", repo, "--file", file, "--cells", a.ctx, "--seed", seed, "--out", str(f), "--budget-min", str(left), "--limit", "200"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    keep = [x[:300] for x in p.stdout.splitlines() if x.startswith(("TREE", "LOADED", "SAMPLING", "BUDGET", "FINISHED", "FATAL"))]; setup += [repo + ": " + x for x in keep]; print("\n".join(x[:300] for x in p.stdout.splitlines() if x.startswith(("ROW", "TREE", "LOADED", "SAMPLING", "BUDGET", "FATAL"))), flush=True)
    if p.returncode or not f.exists(): setup.append(repo + " failed: " + p.stdout[-1500:]); print(p.stdout[-3000:], flush=True)
    if f.exists(): rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
