#!/usr/bin/env python3
"""Probe: questions in later turns of a compacted chat, with and without a look-up for them. Only the head state runs: one tree, one folder name, one process per arm, so the prompts are the same until a look-up appears."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--ctx", default="4096,8192"); ap.add_argument("--arms", default="main,version,again"); ap.add_argument("--chats", default="36"); ap.add_argument("--seeds", default="1"); ap.add_argument("--mode", default="all"); ap.add_argument("--limit", default="180"); ap.add_argument("--budget-min", type=float, default=200)
a = ap.parse_args(); out = Path(a.out).resolve(); rows, setup, T0 = [], [], time.time(); items = [(m, s, x) for m in a.plan.split("+") for s in a.seeds.split(",") for x in a.arms.split(",")] if a.state == "head" else []
for i, (item, seed, arm) in enumerate(items):
    repo, file, effort = item.split(":"); f = out.with_suffix(f".{repo.split('/')[-1]}.{seed}.{arm.replace(' ', '_')}.rows.jsonl"); home = out.parent / "chats"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, J_RULE="1" if arm.startswith("version") else "0", STUDIO_BACKEND=str(Path(a.checkout).resolve() / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", **({"RAG_ARCHIVE_EMBED_MAX_CHUNKS": "0"} if a.mode == "long" else {}), RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); left = (a.budget_min - (time.time() - T0) / 60) / (len(items) - i) * 1.4
    p = subprocess.run([sys.executable, str(HERE / "asks.py"), "--repo", repo, "--file", file, "--arm", arm, "--part", a.chats, "--cells", a.ctx, "--seed", seed, "--out", str(f), "--budget-min", str(left), "--limit", a.limit, "--mode", a.mode] + (["--effort", effort] if effort else []), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    f.with_suffix(".server.log").write_text("\n".join(x[:3000] for x in p.stdout.splitlines()), encoding="utf-8")
    keep = [x[:300] for x in p.stdout.splitlines() if x.startswith(("TREE", "ARM", "LOADED", "SAMPLING", "BUDGET", "FINISHED", "FATAL"))]; setup += [repo + " " + arm + ": " + x for x in keep]; print("\n".join(x[:300] for x in p.stdout.splitlines() if x.startswith(("ROW", "TREE", "ARM", "LOADED", "SAMPLING", "BUDGET", "FATAL"))), flush=True)
    if "internal error" in p.stdout or "Traceback" in p.stdout: L_ = p.stdout.splitlines(); at = [i for i, x in enumerate(L_) if "Traceback" in x or "internal error" in x.lower()][:4]; setup += [arm + " LOG " + "\n".join(L_[max(0, i - 6):i + 60])[:6000] for i in at]
    if p.returncode or not f.exists(): setup.append(repo + " " + arm + " failed: " + p.stdout[-1500:]); print(p.stdout[-3000:], flush=True)
    if f.exists(): rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    shutil.rmtree(home, ignore_errors=True)
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
