"""Runs on a rented CPU machine with Studio installed: suites | grid | boundary | claw (any mix), results in out/."""
import os, subprocess, sys, json, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); py = os.environ["STUDIO_PYTHON"]; backend = os.environ["STUDIO_BACKEND"]
os.makedirs("out", exist_ok=True); homes = os.path.abspath("out_homes"); os.makedirs(homes, exist_ok=True)
env = dict(os.environ, RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", P0_TMP=homes, CLAW_TMP=homes, TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="2")
GRID = dict(c4k=["--ctx", "4096"], c4k_prior=["--ctx", "4096", "--prior", "1"], c8k=["--ctx", "8192"], c8k_prior=["--ctx", "8192", "--prior", "1"], c8k_temp=["--ctx", "8192", "--temporary"],
            c16k=["--ctx", "16384", "--chars", "120000"], c8k_long=["--ctx", "8192", "--chars", "60000"], c32k=["--ctx", "32768", "--chars", "240000"])
rc = 0
def run(args, log, timeout=3000, cwd=None):
    t = time.time()
    with open(log, "w") as f: p = subprocess.run(args, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout, cwd=cwd)
    return p.returncode, time.time() - t, open(log, errors="replace").read()
print("cores", os.cpu_count(), os.environ.get("STUDIO_SHA"), flush=True)
if {"grid", "claw", "boundary", "replay", "lme", "walks"} & set(sys.argv):
    code = "from huggingface_hub import hf_hub_download as d\nfor f in ('tokenizer.json','chat_template.jinja'): d('Qwen/Qwen3.5-4B', f, revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a', local_dir='tok')"
    subprocess.run([py, "-c", code], check=True, env=env)
if {"suites", "clawtests", "boundary"} & set(sys.argv):
    subprocess.run("command -v uv >/dev/null && uv pip install -q --python %s pytest pytest-asyncio pytest-xdist || %s -m pip install -q pytest pytest-asyncio pytest-xdist" % (py, py), shell=True, check=True)
if "grid" in sys.argv:
    def one(item):
        name, args = item
        code, secs, text = run([py, os.path.join(HERE, "p0_evidence_trace.py"), "--backend", backend, "--tok", "tok", "--embed", "real", *args], f"out/grid_{name}.log")
        line = [x for x in text.splitlines() if x.startswith("RESULT")]
        print("GRID", name, "rc", code, f"{secs:.0f}s", line[-1] if line else text[-600:], flush=True); return code
    with ThreadPoolExecutor(3) as pool: rc |= max(pool.map(one, GRID.items()))
if "walks" in sys.argv:
    def walk(item):
        name, ctx = item; e = dict(env, TRAIL=name); log = f"out/walk_{name}_{ctx}.log"; t = time.time()
        with open(log, "w") as f: code = subprocess.run([py, os.path.join(HERE, "trail_trace.py"), "--backend", backend, "--tok", "tok", "--embed", "real", "--ctx", str(ctx)], env=e, stdout=f, stderr=subprocess.STDOUT, timeout=3000).returncode
        text = open(log, errors="replace").read(); vis = [json.loads(x)["vis"] for x in text.splitlines() if x.startswith('{"step"')]; first = [next((i for i, v in enumerate(vis) if v[k]), None) for k in range(6)]
        kept = [sum(v[k] for v in vis[f:]) / len(vis[f:]) for k, f in enumerate(first) if f is not None]
        print("WALK", name, ctx, "rc", code, f"{time.time()-t:.0f}s requests", len(vis), "last prompt", sum(vis[-1]) if vis else text[-500:], "of 6, read facts kept %.2f" % (sum(kept) / max(1, len(kept))), flush=True); return code
    with ThreadPoolExecutor(6) as pool: rc |= max(pool.map(walk, [(n, c) for c in (4096, 8192, 16384) for n in ("trail40", "trail40_late", "trail80", "trail80_late", "inbox40", "inbox40_late", "inbox80")]))
if "replay" in sys.argv:
    import lzma, glob
    data = glob.glob(os.path.join(HERE, "runs_*.json.xz"))[0]; R = json.load(lzma.open(data, "rt")); live = [i for i, r in enumerate(R) if r]; ctxs = [int(x[4:]) for x in sys.argv if x.startswith("ctx=")] or [8192, 16384, 32768]
    jobs = [(c, ",".join(map(str, live[i::12]))) for c in ctxs for i in range(12)]
    def rep(j):
        c, ids = j; tag = f"{c}_{ids.split(',')[0]}"; code, secs, text = run([py, os.path.join(HERE, "replay2.py"), "--backend", backend, "--tok", "tok", "--runs", data, "--ctx", str(c), "--ids", ids, "--refs", "1" if "refs" in sys.argv else "0", "--out", f"out/replay_{tag}.jsonl"], f"out/replay_{tag}.log", timeout=6000)
        print("REPLAY", tag, "rc", code, f"{secs:.0f}s", *[x[:200] for x in text.splitlines() if " served " in x], sep="\n", flush=True)
        if code: print(text[-1500:], flush=True)
        return code
    with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) // 2)) as pool: rc |= max(pool.map(rep, jobs))
if "lme" in sys.argv:
    subprocess.run([py, "-c", "from huggingface_hub import hf_hub_download as d; d('xiaowu0162/longmemeval-cleaned', 'longmemeval_s_cleaned.json', repo_type='dataset', local_dir='lme')"], check=True, env=env)
    env["RAG_ARCHIVE_EMBED_MAX_CHUNKS"] = "100000"; n = next((x[2:] for x in sys.argv if x.startswith("n=")), "40"); W = max(2, (os.cpu_count() or 4) // 2)
    def lme(j):
        c, i = j; code, secs, text = run([py, os.path.join(HERE, "lme_fit.py"), "--backend", backend, "--tok", "tok", "--data", "lme/longmemeval_s_cleaned.json", "--ctx", str(c), "--n", n, "--part", f"{i}/{W}", "--topk", "4,8,12,16", "--out", f"out/lme_{c}_{i}.jsonl"], f"out/lme_{c}_{i}.log", timeout=6000)
        print("LME", c, i, "rc", code, f"{secs:.0f}s", len([x for x in text.splitlines() if x.startswith("LME")]), "rows", text[-400:] if code else "", flush=True); return code
    with ThreadPoolExecutor(W) as pool: rc |= max(pool.map(lme, [(c, i) for c in (8192, 32768) for i in range(W)]))
if "boundary" in sys.argv:
    code, secs, text = run([py, os.path.join(HERE, "boundary_matrix.py"), backend], "out/boundary.log"); rc |= code
    print("BOUNDARY rc", code, f"{secs:.0f}s", flush=True)
if "claw" in sys.argv:
    code, secs, text = run([py, os.path.join(HERE, "fixed_prompt.py"), backend, "tok"], "out/claw_fixed.log"); rc |= code
    print(text[-3000:], flush=True)
if "suites" in sys.argv:
    files = [t for t in open(os.path.join(HERE, "suites.txt")).read().split() if os.path.exists(os.path.join(backend, t))]
    code, secs, text = run([py, "-m", "pytest", *files, "-q", "-n", "10", "--dist", "loadfile", "-p", "no:cacheprovider"], "out/suites.log", timeout=5400, cwd=backend); rc |= code
    print("SUITES rc", code, f"{secs:.0f}s", *[x for x in text.splitlines() if x.startswith(("FAILED", "ERROR")) or " passed" in x][-200:], sep="\n", flush=True)
if "clawtests" in sys.argv:
    import glob
    files = [os.path.relpath(p, backend) for p in glob.glob(os.path.join(backend, "tests", "test_claw_*.py"))]
    code, secs, text = run([py, "-m", "pytest", *files, "-q", "-n", "10", "--dist", "loadfile", "-p", "no:cacheprovider"], "out/clawtests.log", timeout=5400, cwd=backend); rc |= code
    print("CLAWTESTS rc", code, f"{secs:.0f}s", *[x for x in text.splitlines() if x.startswith(("FAILED", "ERROR")) or " passed" in x][-200:], sep="\n", flush=True)
sys.exit(rc)
