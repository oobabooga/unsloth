#!/usr/bin/env python3
"""Probe: the recorded first prompt after a compaction, with the looked-up passages placed five ways. Only the head state runs; the arms are inside it."""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True)
ap.add_argument("--sets", default="chats,facts,longmemeval"); ap.add_argument("--seeds", default="2"); ap.add_argument("--budget-min", type=float, default=150); a = ap.parse_args(); a.out = Path(a.out).resolve(); rows, setup, T0 = [], [], time.time()
items = a.plan.split("+") if a.state == "head" else []
for i, item in enumerate(items):
    repo, file, effort = item.split(":"); f = a.out.with_suffix(f".{repo.split('/')[-1]}.rows.jsonl"); home = a.out.parent / f"home_{i}"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf"))
    left = (a.budget_min - (time.time() - T0) / 60) / (len(items) - i) * 1.5
    p = subprocess.run([sys.executable, str(HERE / "replay.py"), "--repo", repo, "--file", file, "--cells", a.sets, "--seed", a.seeds, "--out", str(f), "--budget-min", str(left)] + (["--effort", effort] if effort else []), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    keep = [x[:300] for x in p.stdout.splitlines() if x.startswith(("TREE", "LOADED", "SAMPLING", "REASONING", "BUDGET", "FINISHED", "ERR", "FATAL"))]; setup += [repo + ": " + x for x in keep]; print("\n".join(keep), flush=True)
    if p.returncode or not f.exists(): setup.append(repo + " failed: " + p.stdout[-1500:]); print(p.stdout[-3000:], flush=True)
    if f.exists(): rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
a.out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
