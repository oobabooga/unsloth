#!/usr/bin/env python3
"""Probe: questions in later turns of a compacted chat, with and without a look-up for them. Only the head state runs: one tree, one folder name, one process per arm, so the prompts are the same until a look-up appears."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True); ap.add_argument("--out", required=True); ap.add_argument("--plan", required=True); ap.add_argument("--ctx", default="4096,8192"); ap.add_argument("--arms", default="main,next,stay,beside"); ap.add_argument("--chats", default="36"); ap.add_argument("--seeds", default="1"); ap.add_argument("--mode", default="all"); ap.add_argument("--limit", default="180"); ap.add_argument("--budget-min", type=float, default=200)
a = ap.parse_args(); out = Path(a.out).resolve(); rows, setup, T0 = [], [], time.time(); items = [(m, s, x) for m in a.plan.split("+") for s in a.seeds.split(",") for x in (a.arms.split(",") if a.state == "head" else [])]
TREES = {}
def tree(arm):
    """main: the base checkout; next: base + the version whose passages always leave at the next question; once: head."""
    head = Path(a.checkout).resolve(); base = head.parent / "base"
    if arm in TREES: return TREES[arm]
    if arm == "next":
        t = head.parent / "next"; shutil.copytree(base, t, ignore=shutil.ignore_patterns(".git", "node_modules", "frontend"), symlinks=True)
        p = subprocess.run(["git", "apply", "--exclude=studio/frontend/*", str(HERE / "next.diff")], cwd=t, env=dict(os.environ, GIT_CEILING_DIRECTORIES=str(head.parent)), capture_output=True, text=True); assert not p.returncode, p.stderr[-800:]
        assert "ONLY_RECALL_PREFIX" in (t / "studio/backend/core/rag/conversation_archive.py").read_text(encoding="utf-8")
    else: t = base if arm in ("main", "again") else head
    has = (t / "studio/backend/core/inference/earlier_recalls.py").exists(); assert not has and ("range(min(edge" in (t / "studio/backend/core/inference/completed_tools.py").read_text(encoding="utf-8")) == (arm == "fix"), (arm, str(t)); TREES[arm] = t; return t
for i, (item, seed, arm) in enumerate(items):
    repo, file, effort = item.split(":"); f = out.with_suffix(f".{repo.split('/')[-1]}.{seed}.{arm.replace(' ', '_')}.rows.jsonl"); home = out.parent / "chats"; home.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, J_RULE="1", J_FORM=arm, STUDIO_BACKEND=str(tree(arm) / "studio" / "backend"), EVAL_STUDIO_HOME=str(home), INSTALL_STUDIO_HOME=os.environ.get("UNSLOTH_STUDIO_HOME", ""), RAG_EMBED_DEVICE="cpu", **({"RAG_ARCHIVE_EMBED_MAX_CHUNKS": "0"} if a.mode == "long" else {}), RAG_EMBED_BACKEND="sentence-transformers", PYTHONUNBUFFERED="1"); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(home))) / "hf")); left = (a.budget_min - (time.time() - T0) / 60) / (len(items) - i) * 1.4
    p = subprocess.run([sys.executable, str(HERE / "asks.py"), "--repo", repo, "--file", file, "--arm", arm, "--part", a.chats, "--cells", a.ctx, "--seed", seed, "--out", str(f), "--budget-min", str(left), "--limit", a.limit, "--mode", a.mode] + (["--effort", effort] if effort else []), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    f.with_suffix(".server.log").write_text("\n".join(x[:3000] for x in p.stdout.splitlines()), encoding="utf-8")
    keep = [x[:300] for x in p.stdout.splitlines() if x.startswith(("TREE", "ARM", "LOADED", "SAMPLING", "BUDGET", "FINISHED", "FATAL"))]; setup += [repo + " " + arm + ": " + x for x in keep]; print("\n".join(x[:300] for x in p.stdout.splitlines() if x.startswith(("ROW", "TREE", "ARM", "LOADED", "SAMPLING", "BUDGET", "FATAL"))), flush=True)
    if "internal error" in p.stdout or "Traceback" in p.stdout: L_ = p.stdout.splitlines(); at = [i for i, x in enumerate(L_) if "Traceback" in x or "internal error" in x.lower()][:4]; setup += [arm + " LOG " + "\n".join(L_[max(0, i - 6):i + 60])[:6000] for i in at]
    if p.returncode or not f.exists(): setup.append(repo + " " + arm + " failed: " + p.stdout[-1500:]); print(p.stdout[-3000:], flush=True)
    if f.exists(): rows += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
    shutil.rmtree(home, ignore_errors=True)
out.write_text(json.dumps(dict(state=a.state, setup=setup, rows=rows), indent=1, ensure_ascii=False), encoding="utf-8")
