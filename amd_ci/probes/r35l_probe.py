#!/usr/bin/env python3
"""Radeon 8060S: seconds until Studio answers a video download plan and a video load, with the files of two trees, one new server per start.
--plan MODEL:ARM:MODE[:clip],...  ARM main or patch. MODE plan (download plan 10 s after the server is up), once (Load 10 s after the server is up), page (Video page opened, plan 1 s later, then Load),
first (nothing downloaded and no compiled Python files yet: Load, first bytes, then Stop)."""
import argparse, hashlib, json, os, re, secrets, shutil, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r35l"; sys.path.insert(0, str(H)); import hubpin
from studio_client import StudioClient, StudioError
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 40)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r35lw"; tmp.mkdir(parents = True, exist_ok = True); O = out.parent / "r35l"; O.mkdir(exist_ok = True); PF = tmp / "pw.txt"; NEW = not PF.exists(); NEW and PF.write_text("r35l-" + secrets.token_hex(8)); pw = PF.read_text()
be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; uh = tmp / "user" / "studio"; uh.mkdir(parents = True, exist_ok = True)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(uh))
PROMPT = "a red fox trots through fresh snow in a pine forest at dawn, its breath steaming, soft golden light between the trees"
HOOK = '''# the moment diffusers, transformers and torchao start to be imported, in which thread and asked by whom
import os, sys, threading, time, traceback
class _F:
    seen = set()
    def find_spec(self, name, path = None, target = None):
        if name in ("diffusers", "transformers", "torchao") and name not in self.seen:
            f = sys._getframe(1)
            while f is not None and f.f_code.co_name in ("find_spec", "_find_spec", "_get_spec", "__enter__", "__exit__"): f = f.f_back
            if f is None or f.f_code.co_name not in ("_find_and_load_unlocked", "_find_and_load"): return None  # only asked whether it is installed
            self.seen.add(name)
            q = [s for s in traceback.extract_stack() if ("backend" in s.filename or "unsloth" in s.filename) and "sitecustomize" not in s.filename][-9:]
            with open(os.path.join(os.environ["R35L_IMP"], "imports_%d.txt" % os.getpid()), "a") as f:
                f.write("%.3f %s [%s] %s\\n" % (time.time(), name, threading.current_thread().name, " > ".join("%s:%d:%s" % (os.path.basename(s.filename), s.lineno, s.name) for s in q)))
sys.meta_path.insert(0, _F())
_here = os.path.dirname(os.path.abspath(__file__))
for _d in sys.path:  # the sitecustomize that this one hides still runs
    _p = os.path.join(_d or ".", "sitecustomize.py")
    if os.path.isfile(_p) and os.path.abspath(os.path.dirname(_p)) != _here:
        exec(compile(open(_p, encoding = "utf-8").read(), _p, "exec"), {"__name__": "sitecustomize", "__file__": _p}); break
'''
MODELS = {"L": ("Lightricks/LTX-2.5-Diffusers", {}, (1280, 704, 121)), "H": ("MiniMaxAI/MiniMax-H3", {}, None), "W": ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", {}, None), "V": ("hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v", {}, None), "A": ("Wan-AI/Wan2.2-T2V-A14B-Diffusers", {}, None)}


def trees():
    d = H.parent.parent / "patches"; root = be.parent.parent; names = [x for x in re.findall(r"^\+\+\+ b/(\S+)$", (d / "r35l.diff").read_text(encoding = "utf-8"), re.M) if "/tests/" not in x]; e = dict(os.environ, GIT_CEILING_DIRECTORIES = str(tmp / "arms"))
    for arm in ("patch", "main"):
        for f in names: q = tmp / "arms" / arm / f; q.parent.mkdir(parents = True, exist_ok = True); shutil.copyfile(root / f, q)
    subprocess.run(["git", "apply", "-R", "--exclude=*/tests/*", str(d / "r35l.diff")], cwd = tmp / "arms" / "main", check = True, env = e)
    return names


def put(arm):
    d = {}
    for f in NAMES: q = be.parent.parent / f; shutil.copyfile(tmp / "arms" / arm / f, q); os.utime(q); d[f.rsplit("/", 1)[-1]] = hashlib.sha256(q.read_bytes()).hexdigest()[:12]
    return d


def big(d):
    n = 0
    for w, _, fs in os.walk(d):
        for f in fs:
            try: s = os.stat(os.path.join(w, f), follow_symlinks = False).st_size
            except OSError: continue
            n += s if s > 8 << 20 else 0
    return n


def asked(x, key, call):
    t = time.time(); x[key + "_at"] = round(t, 2)
    try: v = call(); x[key + "_s"] = round(time.time() - t, 2); return v
    except StudioError as ex:
        x[key + "_s"] = round(time.time() - t, 2)
        if not ex.clean_refusal: raise
        x[key + "_refused"] = f"{ex.status} {ex.detail}"[:400]


def serve(n, model, arm, mode, clip):
    repo, kw, size = MODELS[model]; name = f"{n}_{model}_{arm}_{mode}"; x = {"name": name, "model": model, "arm": arm, "mode": mode}; r["runs"].append(x); save()
    if (time.time() - T0) / 60 > a.lim: x["cut"] = True; save(); return
    x["files"] = put(arm); lp = tmp / f"server_{name}.log"; md = tmp / f"imp_{name}"; md.mkdir(exist_ok = True); (md / "sitecustomize.py").write_text(HOOK, encoding = "utf-8")
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = os.pathsep.join((str(md), str(be))), R35L_IMP = str(md), **({"UNSLOTH_STUDIO_PASSWORD": pw} if NEW and not n else {}))
    if mode == "first":
        c0 = tmp / f"hf_{name}"; e.update(HF_HOME = str(c0), HF_HUB_CACHE = str(c0 / "hub"), HF_XET_CACHE = str(c0 / "xet"), HF_ASSETS_CACHE = str(c0 / "assets"), PYTHONPYCACHEPREFIX = str(tmp / f"pyc_{name}"))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT)
    log = lambda: lp.read_text(encoding = "utf-8", errors = "replace")
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000); t = time.time()
        while True:
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception:
                if time.time() - t > 400: raise
                time.sleep(0.1)
        x["up_s"] = round(time.time() - t, 1); c.login(); time.sleep(25 if mode == "first" else 10)
        if mode == "plan": q = asked(x, "plan", lambda: c.video_download_plan(repo, **kw)) or {}; x["plan_gib"] = round((q.get("total_bytes") or 0) / 2**30, 2); time.sleep(8)
        if mode == "page": c.video_gallery(); time.sleep(1); q = asked(x, "plan", lambda: c.video_download_plan(repo, **kw)) or {}; x["plan_gib"] = round((q.get("total_bytes") or 0) / 2**30, 2)
        if mode == "first":
            asked(x, "answer", lambda: c.video_load(repo, wait = False, memory_mode = "auto", **kw)); t = x["answer_at"]
            while time.time() - t < 90 and not big(c0): time.sleep(0.05)
            x["first_bytes_s"] = round(time.time() - t, 2); u = time.time()
            while time.time() - u < 45 and "diffusers prewarmed" not in log(): time.sleep(0.25)
            x["imported_beside_after_s"] = round(time.time() - t, 2) if "diffusers prewarmed" in log() else None; x["got_gib"] = round(big(c0) / 2**30, 2); x["progress"] = c.video_load_progress(); c.video_unload()
        if mode in ("once", "page"):
            asked(x, "answer", lambda: c.video_load(repo, wait = False, memory_mode = "auto", **kw)); t = x["answer_at"]
            c._wait_loaded("video", 3000, 0.1); x["load_s"] = round(time.time() - t, 2); s = c.video_status(); x["model_load_s"] = s.get("model_load_s")
        print(name, {k: v for k, v in x.items() if k != "files"}, flush = True); save()
        if clip:
            t = time.time(); c.video_generate(PROMPT, width = size[0], height = size[1], num_frames = size[2], seed = 1234, steps = 4); q = c.video_wait(1500, 0.2, 300); x["clip_s"] = round(time.time() - t, 1)
            b = c.video_file(q["video"]["id"]); (O / f"{name}.mp4").write_bytes(b); x["clip_sha"] = hashlib.sha256(b).hexdigest()[:16]; print(name, "CLIP", x["clip_s"], x["clip_sha"], flush = True); save()
            if n == 0: time.sleep(150)  # the kernels of the first clip are built beside it
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
        else: srv.kill()
        srv.wait(60); L = [l for l in log().splitlines() if "assword" not in l and pw not in l]
        (O / f"server_{name}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        x["imports"] = sorted(l for f in md.glob("imports_*.txt") for l in f.read_text(encoding = "utf-8").splitlines() if f.name == f"imports_{srv.pid}.txt" or os.name == "nt")[:12]
        if x.get("error"): print("ERROR", name, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); [shutil.rmtree(tmp / f"{k}_{name}", ignore_errors = True) for k in ("hf", "pyc")]; time.sleep(4)


try:
    NAMES = trees(); r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True)
    for n, q in enumerate(a.plan.split(",")): f = q.split(":"); serve(n, f[0], f[1], f[2], len(f) > 3)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
