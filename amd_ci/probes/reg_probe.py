#!/usr/bin/env python3
"""Probe: test suites of THIS checkout, one JSON line per test. Uses no GPU. Observes only.
--part i/n: that share of the whole backend suite; --files FILE: only the files listed there; --frontend: npm tests, types, lint."""
import argparse, atexit, tempfile, collections, json, os, re, shutil, signal, subprocess, sys, time, zlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; WIN = os.name == "nt"
ap = argparse.ArgumentParser()
ap.add_argument("--state", required=True); ap.add_argument("--checkout", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--part", default=""); ap.add_argument("--files", default=""); ap.add_argument("--frontend", action="store_true"); ap.add_argument("--workers", default="12"); ap.add_argument("--own-venv", action="store_true")
a = ap.parse_args()
root = a.checkout.resolve(); backend = root / "studio" / "backend"
tmp = Path(os.environ.get("RUNNER_TEMP", a.out.resolve().parent)); keep = a.out.resolve().parent / f"files_{a.state}"; keep.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", HIP_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(HERE), TOKENIZERS_PARALLELISM="false")
for k in ("UV_CONSTRAINT", "PIP_CONSTRAINT", "UNSLOTH_STUDIO_HOME", "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"): env.pop(k, None)
if not WIN: env["TMPDIR"] = tempfile.mkdtemp(prefix="w", dir="/tmp"); atexit.register(shutil.rmtree, env["TMPDIR"], True)   # a unix socket path has room for 108 characters
notes = []
def run(cmd, log, limit, cwd=None, extra=None):
    t = time.time()
    with open(keep / log, "a", encoding="utf-8", errors="replace") as f:
        p = subprocess.Popen([str(c) for c in cmd], cwd=cwd, env=dict(env, **(extra or {})), stdout=f, stderr=subprocess.STDOUT, start_new_session=not WIN)
        try: rc = p.wait(limit)
        except subprocess.TimeoutExpired:
            rc = "timeout"
            if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
            else: os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    notes.append(f"{log}: rc {rc} {time.time() - t:.0f}s"); print(notes[-1], flush=True); return rc
def rows(name):
    p = keep / name; worst = {}
    order = ["passed", "xpassed", "xfailed", "xskipped", "skipped", "failed", "error", "collect-error"]
    for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else []:
        i, o, d, w = json.loads(line)
        if i not in worst or order.index(o) > order.index(worst[i][0]): worst[i] = [o, d, w]
    return worst
result = {"state": a.state, "tree": str(root)}
if a.part or a.files:
    py = sys.executable; uv = shutil.which("uv") or next((str(p) for d in (Path.home() / ".local/bin", Path.home() / ".cargo/bin", tmp / "ws49_uv/bin") for p in (d / "uv", d / "uv.exe") if p.exists()), None)
    if not uv: run([py, "-m", "pip", "install", "--target", tmp / "ws49_uv", "uv"], "setup.log", 600); uv = str(tmp / "ws49_uv/bin" / ("uv.exe" if WIN else "uv"))
    if a.own_venv:
        v = tmp / "ws49_venv"; py = str(v / ("Scripts/python.exe" if WIN else "bin/python"))
        if not (v / "ready").exists():
            e = dict(UV_INDEX_STRATEGY="unsafe-best-match", UV_LINK_MODE="copy", UV_NO_CONFIG="1"); peft = re.search(r"^peft==\S+", (root / "studio/backend/requirements/extras-no-deps.txt").read_text(), re.M).group(0)
            steps = [["venv", "--clear", "--python", "3.13", str(v)], ["pip", "install", "--python", py, "-r", "studio/backend/requirements/studio.txt"],
                     ["pip", "install", "--python", py, *"python-multipart aiofiles sqlalchemy cryptography psutil pyyaml jinja2 mammoth unpdf requests numpy<3 pytest<9.2 pytest-asyncio pytest-xdist pytest-timeout httpx soundfile librosa".split()],
                     ["pip", "install", "--python", py, "--index-url", "https://download.pytorch.org/whl/cpu", "--extra-index-url", "https://pypi.org/simple", "torch>=2.4,<2.15", "torchaudio<2.12"],
                     ["pip", "install", "--python", py, "transformers>=4.51,<=5.27.1", peft, "torchao"]]
            for s in steps:
                if run([uv, *s], "setup.log", 1800, root, e) != 0: print((keep / "setup.log").read_text()[-3000:]); sys.exit(3)
            run([py, "studio/install_hnsw_prebuilt.py", "--strict", "--json"], "setup.log", 900, root); (v / "ready").touch()
    else:
        run([uv or "uv", "pip", "install", "--python", py, "pytest<9.2", "pytest-asyncio", "pytest-xdist", "pytest-timeout", "httpx", "mammoth", "unpdf"], "setup.log", 1200)
    notes.append("bwrap " + str(None if WIN else shutil.which("bwrap") and subprocess.run(["bwrap", "--ro-bind", "/", "/", "--unshare-user", "true"], capture_output=True).returncode))
    everything = sorted(p.relative_to(backend).as_posix() for pat in ("test_*.py", "*_test.py") for p in (backend / "tests").rglob(pat))
    if a.files: files = [f for f in (HERE / a.files).read_text().split() if (backend / f).exists()]
    else: i, n = map(int, a.part.split("/")); files = [f for f in everything if zlib.crc32(f.encode()) % n == i]
    wf = (root / ".github/workflows/studio-backend-ci.yml").read_text(encoding="utf-8"); alone = set(re.findall(r"--ignore=(tests/\S+\.py)", wf))
    first = [f for f in files if f not in alone]; serial = [f for f in files if f in alone]
    base = [py, "-m", "pytest", "-p", "ws49_report", "-p", "no:cacheprovider", "-q", "--tb=short", "--timeout=330", "--timeout-method=thread", "-k", "not llama_cpp_load_progress_live"]
    (keep / "args.txt").write_text("\n".join(first))   # a command line cannot hold them all on Windows
    k = 400
    for j in range(0, len(first), k): run([*base, "-n", a.workers, "--dist", "loadgroup", *first[j:j + k]], "suite.log", 5400, backend, {"WS49_REPORT": str(keep / "suite.jsonl")})
    if serial: run([*base, *serial], "serial.log", 3600, backend, {"WS49_REPORT": str(keep / "suite.jsonl")})
    got = rows("suite.jsonl"); bad = sorted({i.split("::")[0] for i, r in got.items() if r[0] in ("failed", "error", "collect-error")}); seen = {i.split("::")[0] for i in got}
    never = [f for f in files if f not in seen]; t0 = time.time()
    for f in (bad + never)[:150]:   # what failed, or never reported: again, each file by itself
        if time.time() - t0 > 2400: notes.append("rerun stopped at " + f); break
        run([*base, f], "again.log", 900, backend, {"WS49_REPORT": str(keep / "again.jsonl")})
    again = rows("again.jsonl")
    result.update(files=len(files), tests=len(got), outcomes=dict(collections.Counter(r[0] for r in got.values())), never=never, bad_files=bad,
                  red_twice=sorted(i for i, r in again.items() if r[0] in ("failed", "error", "collect-error")))
if a.frontend:
    fe = root / "studio" / "frontend"; node = tmp / "ws49_node"; e = {}
    if not (node / "bin/node").exists():
        node.mkdir(exist_ok=True); run(["bash", "-c", f"curl -fsSL https://nodejs.org/dist/latest-v22.x/ | grep -o 'node-v22[0-9.]*-linux-x64.tar.xz' | head -1 | xargs -I@ curl -fsSL https://nodejs.org/dist/latest-v22.x/@ | tar xJ --strip-components=1 -C {node} && PATH={node}/bin:$PATH npm install -g npm@11 --no-fund --no-audit"], "fe_setup.log", 900)
    e["PATH"] = f"{node}/bin:" + env["PATH"]; e["UNSLOTH_DISABLE_UPDATE_CHECK"] = "1"
    run(["npm", "ci", "--no-fund", "--no-audit"], "fe_setup.log", 1500, fe, e)
    result["frontend"] = {n: run(["npm", "run", *c], f"fe_{n}.log", 2400, fe, e) for n, c in dict(typecheck=["typecheck"], lint=["lint"], i18n=["i18n:check:strict"]).items()}
    t = [f for f in sorted(p.relative_to(fe).as_posix() for p in (fe / "tests").rglob("*.test.ts"))]
    result["frontend"]["tests"] = run(["node", "--experimental-strip-types", "--test", "--test-reporter=junit", f"--test-reporter-destination={keep / 'fe_tests.xml'}", *t], "fe_tests.log", 3000, fe, e); result["frontend"]["test_files"] = len(t)
result["notes"] = notes
a.out.write_text(json.dumps(result, indent=1), encoding="utf-8"); print(json.dumps(result)[:6000])
