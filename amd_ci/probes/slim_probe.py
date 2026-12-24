#!/usr/bin/env python3
"""Probe: recorded runs replayed through THIS checkout's tool loop without a model; keeps every prompt. Uses no GPU. Observes only."""
import argparse, concurrent.futures as cf, hashlib, json, os, pathlib, shutil, subprocess, sys, tarfile, time, zipfile
HERE = pathlib.Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=pathlib.Path); ap.add_argument("--out", required=True, type=pathlib.Path)
ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--capture", default="base"); ap.add_argument("--sessions", default="0:30"); ap.add_argument("--only", default="")
a = ap.parse_args()
backend = a.checkout.resolve() / "studio" / "backend"
work = pathlib.Path(os.environ.get("RUNNER_TEMP", a.out.resolve().parent)) / f"slim_{a.state}"; shutil.rmtree(work, ignore_errors=True)
for d in ("dump", "cap", "homes", "obs"): (work / d).mkdir(parents=True)
tarfile.open(HERE / "slim_tok.tar.xz").extractall(work); tok = work / "census-tokenizer"
env = dict(os.environ, P0_TMP=str(work / "homes"), RAG_EMBED_DEVICE="cpu", RAG_EMBED_BACKEND="sentence-transformers", OMP_NUM_THREADS="2", TOKENIZERS_PARALLELISM="false", RAYON_NUM_THREADS="2", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", PYTHONHASHSEED="0", PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
env.setdefault("HF_HOME", str(pathlib.Path(os.environ.get("AMD_CI_WORK", str(work))) / "hf"))
def run(name, cmd, **extra):
    e = dict(env, **extra)
    if a.capture in (a.state, "both"): e["CAP"] = str(work / "cap" / name)
    t = time.time()
    try: p = subprocess.run([sys.executable, str(HERE / "slim_hook.py"), *cmd], env=e, cwd=work, capture_output=True, text=True, errors="replace", timeout=1500); rc, said, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired: rc, said, err = -9, "", "timeout"
    (work / "dump" / f"{name}.log").write_text(said[-200000:] + "\n--\n" + err[-4000:], encoding="utf-8")
    return dict(name=name, rc=rc, secs=round(time.time() - t, 1), err=err[-300:] if rc else "")
cases = json.loads((HERE / "slim_cases.json").read_text())
names = [n for n in cases if a.only in n]
def one(n):
    r = cases[n]; f = work / "obs" / f"{n}.json"; f.write_text(json.dumps(dict(rows=[r])))
    return run(n, [str(HERE / "slim_calls.py"), "--backend", str(backend), "--tok", str(tok), "--embed", "real", "--ctx", str(r["ctx"]), "--dump", str(work / "dump" / n)], OBS=str(f), TASK=r["task"], SEED=str(r["seed"]))
def sess(k):
    return run(f"session{k}", [str(HERE / "slim_sessions.py"), "--backend", str(backend), "--tok", str(tok), "--runs", str(HERE / "slim_runs.json.xz"), "--ctx", "8192", "--ids", str(k), "--dump", str(work / "dump" / "s"), "--out", str(work / "dump" / f"session{k}.jsonl")])
rows = [one(names[0])]; env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
lo, hi = map(int, a.sessions.split(":"))
with cf.ThreadPoolExecutor(a.jobs) as ex:
    fs = [ex.submit(one, n) for n in names[1:]] + [ex.submit(sess, k) for k in range(lo, hi)]
    for f in cf.as_completed(fs): rows.append(f.result()); print(rows[-1], flush=True)
keep = a.out.resolve().parent / f"files_{a.state}"; keep.mkdir(exist_ok=True)
def pack(name, d):
    with zipfile.ZipFile(keep / name, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(d.iterdir()): z.write(f, f.name)
pack("dump.zip", work / "dump"); pack("cap.zip", work / "cap")
sha = {f.name: hashlib.sha1(f.read_bytes()).hexdigest()[:12] for f in sorted((work / "dump").glob("*.txt"))}
vis = {}
for n in names:
    got = [json.loads(x) for x in (work / "dump" / f"{n}.log").read_text(encoding="utf-8").splitlines() if x.startswith('{"step"')]
    vis[n] = [[r["tok"], "".join(map(str, r["vis"]))] for r in got]
a.out.write_text(json.dumps(dict(state=a.state, tree=str(backend), rows=sorted(rows, key=lambda r: r["name"]), sha=sha, vis=vis)), encoding="utf-8")
