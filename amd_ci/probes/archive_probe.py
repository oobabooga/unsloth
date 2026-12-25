#!/usr/bin/env python3
"""Probe: seconds to the first token around a saved chat's first compaction. main and THIS checkout take turns on one machine; the base state only reports."""
import argparse, json, os, shutil, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--main-sha", required=True); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--budget-min", type=float, default=190); ap.add_argument("--parts", default="first,warm,llama,gap,cpu,plain")
a = ap.parse_args(); T0 = time.time()
if a.state == "base": a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": [], "setup": ["skipped: both arms run in the head state"]})); sys.exit(0)
root = a.checkout.resolve(); work = a.out.resolve().parent / "arms"; work.mkdir(parents=True, exist_ok=True)
sh = lambda *c, **k: subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **k)
d = work / "main"; sh("git", "init", "-q", str(d)); print(sh("git", "-C", str(d), "fetch", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", a.main_sha).stdout[-400:]); print(sh("git", "-C", str(d), "checkout", "-q", "FETCH_HEAD").stdout[-400:])
b_ = work / "branch"; shutil.rmtree(b_, ignore_errors=True); shutil.copytree(root, b_, symlinks=True, ignore=lambda at, names: [n for n in names if n in (".git", "node_modules", "arms", "hf") or Path(at) / n == work]); sh("git", "init", "-q", str(b_))
print(sh("git", "-C", str(b_), "apply", "-R", "-v", str(HERE / "by_time.diff")).stdout[-400:])
assert "_PREWARM_BATCH_S" in (root / "studio/backend/core/rag/conversation_archive.py").read_text() and "_PREWARM_BATCH_S" not in (b_ / "studio/backend/core/rag/conversation_archive.py").read_text()
t_ = work / "main_t"; shutil.rmtree(t_, ignore_errors=True); shutil.copytree(d, t_, symlinks=True, ignore=lambda at, names: [n for n in names if n == ".git"]); sh("git", "init", "-q", str(t_)); print(sh("git", "-C", str(t_), "apply", "-v", str(HERE / "threads.diff")).stdout[-400:])
assert "fit_torch_to_physical_cores" in (t_ / "studio/backend/core/rag/embeddings.py").read_text() and "fit_torch_to_physical_cores" not in (b_ / "studio/backend/core/rag/embeddings.py").read_text() and "warm_if_cheap" in (b_ / "studio/backend/core/rag/embeddings.py").read_text()
TREES = {"main_t": t_, "main": d, "main2": d, "branch": b_, "fix": root}  # branch = the pull request's head, fix = with batches sized by time
assert "warm_if_cheap" in (root / "studio/backend/core/rag/embeddings.py").read_text() and "warm_if_cheap" not in (d / "studio/backend/core/rag/embeddings.py").read_text()
from huggingface_hub import hf_hub_download
env = dict(os.environ, TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1", PYTHONHASHSEED="0", P0_TMP=str(work)); env.setdefault("HF_HOME", str(Path(os.environ.get("AMD_CI_WORK", str(work))) / "hf"))
REPO = "unsloth/Qwen3.5-4B-GGUF"; path = hf_hub_download(REPO, "Qwen3.5-4B-UD-Q4_K_XL.gguf", cache_dir=None if "HF_HOME" in os.environ else env["HF_HOME"] + "/hub")
rows, log = [], [f"cores {os.cpu_count()} load {os.getloadavg()}"]
save = lambda: a.out.write_text(json.dumps({"state": a.state, "rc": 0, "rows": rows, "setup": log}))
for kind in ("sentence-transformers", "llama-server"):  # files on disk, as after any earlier compaction or upload
    p = sh(sys.executable, "-c", f"import os,sys,tempfile; os.environ['UNSLOTH_STUDIO_HOME']=tempfile.mkdtemp(); sys.path[:0]=[{str(d / 'studio/backend')!r},{str(HERE)!r}]\nfrom pin import pin_llama_cpp; pin_llama_cpp()\nfrom core.rag import embeddings as E; print('PREFETCH', len(E.encode(['warm up'])), type(E._backend).__name__)\nos._exit(0)", env={**env, "RAG_EMBED_BACKEND": kind, "RAG_EMBED_DEVICE": "cpu"}, timeout=900); log.append(kind + ": " + ([x for x in p.stdout.splitlines() if "PREFETCH" in x] or [p.stdout[-600:]])[0])
def run(arm, chats, rep, **extra):
    if time.time() - T0 > a.budget_min * 60:
        if "BUDGET" not in log: log.append("BUDGET"); save()
        return
    try: text = sh(sys.executable, str(HERE / "archive_run.py"), "--backend", str(TREES[arm] / "studio/backend"), "--label", arm, "--gguf", path, "--repo", REPO, "--chats", json.dumps(chats), env={**env, **extra}, timeout=1500).stdout
    except subprocess.TimeoutExpired as e: text = "TIMEOUT " + str(e.stdout)[-600:]
    got = [json.loads(x[5:]) for x in text.splitlines() if x.startswith("ROWA ")]
    note = [x[:220] for x in text.splitlines() if x.startswith(("STARTUP", "WARM", "LOADED", "THREADS"))]
    if len(got) < len(chats): log.append(f"FAILED {arm} rep {rep} {json.dumps(chats)[:200]}: {text[-1500:]}"); print(log[-1], flush=True)
    for r in got: r.update(rep=rep, backend=extra.get("RAG_EMBED_BACKEND", "auto"), note=note); rows.append(r); print("ROW", json.dumps({**r, "asks": [{k: v for k, v in q.items() if k not in ("log", "pause")} for q in r["asks"]]})[:1800], flush=True)
    save()
for arm in ("main", "main_t", "fix", "main"):
    t = sh(sys.executable, str(HERE / "archive_run.py"), "--backend", str(TREES[arm] / "studio/backend"), "--label", arm, "--gguf", path, "--repo", REPO, "--chats", '[{"micro": 1}]', env=env, timeout=900).stdout
    log += [x for x in t.splitlines() if x.startswith(("THREADS", "MICRO"))] or ["MICRO none: " + t[-500:]]; print("\n".join(log[-7:]), flush=True)
save()
if a.parts == "again":
    f = lambda ctx, pause, embed, **k: dict(ctx=ctx, kind="first", pause=pause, embed=embed, **k); g = lambda ctx, gap, embed, **k: dict(ctx=ctx, kind="gap", gap=gap, embed=embed, **k); L = dict(RAG_EMBED_BACKEND="llama-server", RAG_EMBED_DEVICE="cpu")
    for rep in range(a.reps):
        turn = lambda *arms: [arms[(rep + k) % len(arms)] for k in range(len(arms))]; s_ = 100 * rep
        for arm in turn("main", "branch", "main_t", "fix", "main2"): run(arm, [f(32768, 20, "cold", seed=s_)], rep)
        for arm in turn("main", "branch", "fix"): run(arm, [g(32768, x, "warm", seed=s_ + 70 + x) for x in (3, 6)], rep)
        for arm in turn("main", "main_t", "branch", "fix"): run(arm, [f(8192, 20, "cold", seed=s_)], rep)
        for arm in turn("main", "fix"): run(arm, [f(32768, 20, "warm", seed=s_ + 1), f(32768, 0, "warm", seed=s_ + 2), f(8192, 20, "warm", seed=s_ + 3), f(8192, 0, "warm", seed=s_ + 4)], rep)
        for arm in turn("main", "branch", "fix"): run(arm, [g(32768, 6, "cold", seed=s_ + 56)], rep)
        if rep < 3:
            for arm in turn("main", "fix"): run(arm, [g(8192, 6, "cold", seed=s_ + 46, cpu=True)], rep); run(arm, [f(8192, 20, "cold", seed=s_ + 12, cpu=True)], rep)
    log.append(f"minutes {(time.time() - T0) / 60:.0f} load {os.getloadavg()}"); save(); sys.exit(0)
P = a.parts.split(",")
for rep in range(a.reps):
    pair = ["main", "branch"] if rep % 2 == 0 else ["branch", "main"]; f = lambda ctx, pause, embed, **k: dict(ctx=ctx, kind="first", pause=pause, embed=embed, seed=100 * rep + k.pop("n", 0), **k); g = lambda ctx, gap, embed, **k: dict(ctx=ctx, kind="gap", gap=gap, embed=embed, seed=100 * rep + 50 + gap + k.pop("n", 0), **k)
    if "first" in P:
        for ctx in (32768, 8192):
            for pause in (20, 0):
                for arm in pair + (["main2"] if pause else []): run(arm, [f(ctx, pause, "cold")], rep)
    if "warm" in P:
        for arm in pair: run(arm, [f(ctx, pause, "warm", n=i + 1) for i, (ctx, pause) in enumerate(((32768, 20), (32768, 0), (8192, 20), (8192, 0)))], rep)
    if "gap" in P:
        for arm in pair: run(arm, [g(32768, x, "warm", n=20) for x in (1, 3, 6)], rep)
        for x in (1, 3, 6):
            for arm in pair: run(arm, [g(32768, x, "cold")], rep)
    if "llama" in P and rep < 3:
        L = dict(RAG_EMBED_BACKEND="llama-server", RAG_EMBED_DEVICE="cpu")
        for arm in pair: run(arm, [f(32768, 20, "cold", n=10)], rep, **L)
        for arm in pair: run(arm, [f(32768, 20, "warm", n=11), g(32768, 3, "warm", n=30)], rep, **L)
        if rep == 0: run("branch", [f(32768, 20, "cold", n=10)], rep, RAG_EMBED_BACKEND="llama-server")
    if "cpu" in P and rep < 3:
        for arm in pair: run(arm, [f(8192, 20, "cold", n=12, cpu=True)], rep)
        for x in (3, 6):
            for arm in pair: run(arm, [g(8192, x, "cold", n=40, cpu=True)], rep)
    if "plain" in P and rep < 3:
        for arm in pair: run(arm, [f(32768, 20, "cold", n=13, plain=True)], rep)
log.append(f"minutes {(time.time() - T0) / 60:.0f} load {os.getloadavg()}"); save()
