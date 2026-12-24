#!/usr/bin/env python3
"""Probe: recorded runs replayed through THIS checkout's tool loop without a model; keeps every prompt. Uses no GPU. Observes only."""
import argparse, concurrent.futures as cf, hashlib, json, os, pathlib, shutil, subprocess, sys, tarfile, time, zipfile
HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=pathlib.Path); ap.add_argument("--out", required=True, type=pathlib.Path)
ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--capture", default="base"); ap.add_argument("--sessions", default="0:30"); ap.add_argument("--only", default=""); ap.add_argument("--skip", default="", help="states that replay nothing"); ap.add_argument("--abl", action="store_true"); ap.add_argument("--tests", default=""); ap.add_argument("--cut", action="store_true"); ap.add_argument("--qa", default="", help="state"); ap.add_argument("--mutate", default="", help="state")
a = ap.parse_args()
backend = a.checkout.resolve() / "studio" / "backend"
work = pathlib.Path(os.environ.get("RUNNER_TEMP", a.out.resolve().parent)) / f"slim_{a.state}"; shutil.rmtree(work, ignore_errors=True)
for d in ("dump", "cap", "obs", "tests"): (work / d).mkdir(parents=True)
homes = pathlib.Path(os.environ.get("SLIM_HOMES", "/tmp/slimwk")); shutil.rmtree(homes, ignore_errors=True); homes.mkdir(parents=True)
tok = work / "census-tokenizer"
if (HERE / "slim_tok.tar.xz").exists(): tarfile.open(HERE / "slim_tok.tar.xz").extractall(work)
env = dict(os.environ, P0_TMP=str(homes), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="2", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED="0", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
env.setdefault("HF_HOME", str(pathlib.Path(os.environ.get("AMD_CI_WORK", str(work))) / "hf"))
def run(name, cmd, **extra):
    e = dict(env, NAME=name, **extra)
    if a.capture in (a.state, "both"): e["CAP"] = str(work / "cap" / name)
    t = time.time()
    try: p = subprocess.run([sys.executable, str(HERE / "slim_hook.py"), *cmd], env=e, cwd=work, capture_output=True, text=True, errors="replace", timeout=1500); rc, said, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired: rc, said, err = -9, "", "timeout"
    (work / "dump" / f"{name}.log").write_text(said[-200000:] + "\n--\n" + err[-4000:], encoding="utf-8")
    return dict(name=name, rc=rc, secs=round(time.time() - t, 1), err=err[-300:] if rc else "")
cases = json.loads((HERE / "slim_cases.json").read_text())
names = [n for n in cases if a.only in n]
# The same calls in a chat that cannot be saved: those drop results without a reset.
names += ["tmp_" + n for n in names if not cases[n]["task"].endswith(("+chat", "after_chat"))][::3]
if a.state in a.skip.split(","): names = []
def one(n):
    r = cases[n.removeprefix("tmp_")]; f = work / "obs" / f"{n}.json"; f.write_text(json.dumps(dict(rows=[r])))
    return run(n, [str(HERE / "slim_calls.py"), "--backend", str(backend), "--tok", str(tok), "--embed", "real", "--ctx", str(r["ctx"]), "--dump", str(work / "dump" / n), *(["--temporary"] if n.startswith("tmp_") else [])], OBS=str(f), TASK=r["task"], SEED=str(r["seed"]))
def sess(k):
    return run(f"session{k}", [str(HERE / "slim_sessions.py"), "--backend", str(backend), "--tok", str(tok), "--runs", str(HERE / "slim_runs.json.xz"), "--ctx", "8192", "--ids", str(k), "--dump", str(work / "dump" / "s"), "--out", str(work / "dump" / f"session{k}.jsonl")])
rows = [one(n) for n in names[:1]]; plain = dict(env); env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
lo, hi = map(int, a.sessions.split(":")) if names else (0, 0)
with cf.ThreadPoolExecutor(a.jobs) as ex:
    fs = [ex.submit(one, n) for n in names[1:]] + [ex.submit(sess, k) for k in range(lo, hi)]
    for f in cf.as_completed(fs): rows.append(f.result()); print(rows[-1], flush=True)
keep = a.out.resolve().parent / f"files_{a.state}"; keep.mkdir(exist_ok=True)
def pack(name, d):
    with zipfile.ZipFile(keep / name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()): z.write(f, f.name)
pack("dump.zip", work / "dump"); 
if a.capture in (a.state, "both") and not a.abl: pack("cap.zip", work / "cap")
said = {}
if names: said["prefix"] = subprocess.run([sys.executable, str(HERE / "slim_prefix.py"), str(work / "dump"), "3"], capture_output=True, text=True).stdout[-3000:]
if a.abl and names and a.capture in (a.state, 'both'):
    (work / "facts.json").write_text((HERE / "slim_facts.json").read_text()); shutil.copy(HERE / "slim_variants.py", work / "variants.py")
    p = subprocess.run([sys.executable, str(HERE / "slim_abl.py"), str(backend), str(tok), str(work / "cap"), str(work / "variants.py"), str(work / "tests" / "abl.jsonl"), os.environ.get("SLIM_CPU", "28")], env=env, cwd=work, capture_output=True, text=True); said["abl"] = p.stdout + p.stderr[-3000:]
if a.cut:
    p = subprocess.run([sys.executable, str(HERE / "slim_cutdiff.py"), str(backend), str(work / "dump" / "cut.txt")], env=env, cwd=work, capture_output=True, text=True); said["cut"] = p.stdout + p.stderr[-3000:]
if a.qa in ("both", a.state):
    if a.qa == "both": env["PLAIN"] = str(work / "tests" / "qa.jsonl")
    p = subprocess.run([sys.executable, str(HERE / "slim_qa.py"), str(backend), os.environ.get("SLIM_CPU", "28")], env=env, cwd=work, capture_output=True, text=True); said["qa"] = p.stdout + p.stderr[-3000:]
def test(t):
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", "--durations=8", f"tests/{t}"], cwd=backend, env=dict(plain, UNSLOTH_STUDIO_HOME=str(work / "tests" / t)), capture_output=True, text=True, errors="replace")
    return t, [x[:300] for x in p.stdout.splitlines() if x.startswith(("FAILED", "ERROR")) or " passed" in x or " failed" in x or "s call " in x][-60:], p.stdout[-6000:] if p.returncode else ""
if a.tests:
    with cf.ThreadPoolExecutor(8) as ex: said["tests"] = list(ex.map(test, [t for t in a.tests.split(",") if (backend / "tests" / t).exists()]))
if a.mutate == a.state:
    ns = {}; exec((HERE / "slim_variants.py").read_text(), ns)
    def mutant(v):
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "slim_mutate", "-rfE", "tests/test_turn_record.py", "tests/test_cut_matches.py", "tests/test_large_call_keeps_its_result.py", "tests/test_elided_calls_stay.py"], cwd=backend, env=dict(plain, VARIANT=v, MUTATE_BACKEND=str(backend), PYTHONPATH=str(HERE), UNSLOTH_STUDIO_HOME=str(work / "tests" / f"m_{v}")), capture_output=True, text=True, errors="replace")
        return v, [x[:200].split(" - ")[0].split("::")[-1] for x in p.stdout.splitlines() if x.startswith(("FAILED", "ERROR"))], (p.stdout.strip().splitlines() or [p.stderr[-300:]])[-1]
    with cf.ThreadPoolExecutor(int(os.environ.get("SLIM_CPU", "14"))) as ex: said["mutants"] = list(ex.map(mutant, ["", *ns["V"]]))
for f in (work / "tests").glob("*.jsonl"): shutil.copy(f, keep)
sha = {f.name: hashlib.sha1(f.read_bytes()).hexdigest()[:12] for f in sorted((work / "dump").glob("*.txt"))}
vis = {}
for n in names:
    got = [json.loads(x) for x in (work / "dump" / f"{n}.log").read_text(encoding="utf-8").splitlines() if x.startswith('{"step"')]
    vis[n] = [[r["tok"], "".join(map(str, r["vis"]))] for r in got]
a.out.write_text(json.dumps(dict(state=a.state, tree=str(backend), rows=sorted(rows, key=lambda r: r["name"]), sha=sha, vis=vis, said=said)), encoding="utf-8")
