#!/usr/bin/env python3
"""Radeon 8060S, Windows: how long LTX-2.5 takes to load with the files of two trees, one server per start.
--plan MODEL:ARM:MODE[:CLIP],... ARM = main, patch, or force (patch, and the PC is said to have 100 GiB of RAM set aside for the GPU), or less (force, and 68 GiB of promised memory less than there is: the encoder waits); MODE = page (Video page open 10 s before Load), once (Load at once), stop (page, Load, stopped while the text encoder is copied, then loaded again)."""
import argparse, ctypes, hashlib, json, os, re, secrets, shutil, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r35g"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 40); p.add_argument("--model", default = "Lightricks/LTX-2.5-Diffusers")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r35gw"; tmp.mkdir(parents = True, exist_ok = True); O = out.parent / "r35g"; O.mkdir(exist_ok = True); PF = tmp / "pw.txt"; NEW = not PF.exists(); NEW and PF.write_text("r35g-" + secrets.token_hex(8)); pw = PF.read_text()
be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; uh = tmp / "user" / "studio"; uh.mkdir(parents = True, exist_ok = True)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(uh))
PROMPT = "a red fox trots through fresh snow in a pine forest at dawn, its breath steaming, soft golden light between the trees"
MEM = '''# this process's own graphics memory, 10 times a second: time, allocated, reserved
import os, sys, threading, time
def _w():
    f = None
    while True:
        time.sleep(0.1)
        try:
            u = sys.modules.get("utils.hardware")
            if os.environ.get("R35G_OWN") and u is not None and hasattr(u, "rocm_windows_apu_own_free_bytes") and not hasattr(u, "_r35g"):
                u.rocm_windows_apu_own_free_bytes = lambda *a: 100 << 30; u._r35g = 1; print("R35G own memory told", flush = True)
            w = sys.modules.get("core.inference.windows_free_pages")
            if os.environ.get("R35G_LESS") and w is not None and hasattr(w, "_memory_status_mib") and not hasattr(w, "_r35g"):
                _real, _less = w._memory_status_mib, int(os.environ["R35G_LESS"]); w._memory_status_mib = lambda: (lambda q: (q[0], q[1] - _less))(_real()); w._r35g = 1; print("R35G Windows is said to promise", _less, "MiB less", flush = True)
            t = sys.modules.get("torch")
            if t is None or not t.cuda.is_initialized(): continue
            f = f or open(os.path.join(os.environ["R35G_MEM"], "mem_%d.txt" % os.getpid()), "a", buffering = 1)
            f.write("%.2f %d %d\\n" % (time.time(), t.cuda.memory_allocated(0), t.cuda.memory_reserved(0)))
        except Exception: pass
threading.Thread(target = _w, daemon = True).start()
_here = os.path.dirname(os.path.abspath(__file__))
for _d in sys.path:  # the sitecustomize that this one hides still runs
    _p = os.path.join(_d or ".", "sitecustomize.py")
    if os.path.isfile(_p) and os.path.abspath(os.path.dirname(_p)) != _here:
        exec(compile(open(_p, encoding = "utf-8").read(), _p, "exec"), {"__name__": "sitecustomize", "__file__": _p}); break
'''


class Status(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in ("total", "avail", "page_total", "page_avail", "v_total", "v_avail", "v_ext")]


def pc():
    """(free RAM, promised memory, promise limit) of the whole PC in GiB."""
    if os.name != "nt": return 0.0, 0.0, 0.0
    s = Status(); s.length = ctypes.sizeof(s); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return tuple(round(x / 2**30, 2) for x in (s.avail, s.page_total - s.page_avail, s.page_total))


class Watch(threading.Thread):
    def __init__(self, path): super().__init__(daemon = True); self.f = open(path, "w"); self.rows = []; self.on = True; self.start()
    def run(self):
        while self.on:
            v = (round(time.time(), 2), *pc()); self.rows.append(v); self.f.write(" ".join(map(str, v)) + "\n"); time.sleep(0.1)
    def span(self, t, u):
        q = [v for v in self.rows if t <= v[0] <= u]; return {"min_free_ram": min(v[1] for v in q), "max_promised": max(v[2] for v in q), "limit": q[-1][3]} if q else None
    def end(self): self.on = False; self.join(); self.f.close()


def trees():
    """arms/patch = the checkout's own changed files, arms/main = without the patch."""
    d = H.parent.parent / "patches"; root = be.parent.parent; names = [x for x in re.findall(r"^\+\+\+ b/(\S+)$", (d / "r35g.diff").read_text(encoding = "utf-8"), re.M) if "/tests/" not in x]; e = dict(os.environ, GIT_CEILING_DIRECTORIES = str(tmp / "arms"))
    for arm, back in (("patch", None), ("main", "r35g.diff")):
        for f in names: q = tmp / "arms" / arm / f; q.parent.mkdir(parents = True, exist_ok = True); shutil.copyfile(root / f, q)
        if back: subprocess.run(["git", "apply", "-R", "--exclude=*/tests/*", str(d / back)], cwd = tmp / "arms" / arm, check = True, env = e)
    return names


def put(arm):
    """The files of one tree into the checkout, their digests as proof."""
    d = {}
    for f in NAMES: q = be.parent.parent / f; shutil.copyfile(tmp / "arms" / ("main" if arm == "main" else "patch") / f, q); os.utime(q); d[f.rsplit("/", 1)[-1]] = hashlib.sha256(q.read_bytes()).hexdigest()[:12]
    return d


BUILT = set()
MODELS = {"L": ("Lightricks/LTX-2.5-Diffusers", {}, (1280, 704, 121)), "A": ("QuantStack/Wan2.2-T2V-A14B-GGUF", dict(model_kind = "gguf", gguf_filename = "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"), (832, 480, 33))}


def bench():
    f = max((q for q in (tmp / "hf/hub").rglob("*.safetensors") if q.is_file() and q.stat().st_size < 14e9), key = lambda q: q.stat().st_size); print("bench", f, flush = True)
    q = subprocess.run([sys.executable, str(H / "bench.py"), str(f)], capture_output = True, text = True, timeout = 900, env = env); m = re.search(r"^BENCH (.*)$", q.stdout, re.M); r["bench"] = json.loads(m[1]) if m else (q.stdout + q.stderr)[-1500:]; print(json.dumps(r["bench"]), flush = True); save()


def serve(n, model, arm, mode, clip):
    if model == "B": return bench()
    from studio_client import StudioClient
    repo, kw, size = MODELS[model]; name = f"{n}_{model}_{arm}_{mode}"; x = {"name": name, "arm": arm, "mode": mode}; r["runs"].append(x); save()
    if (time.time() - T0) / 60 > a.lim: x["cut"] = True; save(); return
    x["files"] = put(arm); lp = tmp / f"server_{name}.log"; md = tmp / f"mem_{name}"; md.mkdir(exist_ok = True); (md / "sitecustomize.py").write_text(MEM, encoding = "utf-8")
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = os.pathsep.join((str(be), str(md))), R35G_MEM = str(md), **({"R35G_OWN": "1"} if arm in ("force", "less") else {}), **({"R35G_LESS": "70000"} if arm == "less" else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if NEW and not n else {}))
    x["before"] = pc(); w = Watch(O / f"{name}_pc.txt")
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT)
    log = lambda: lp.read_text(encoding = "utf-8", errors = "replace")
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.1)
        c.login()
        if mode != "once": c.video_gallery(); time.sleep(10)
        if mode == "stop":
            t = time.time(); x["stop_request_at"] = t; c.video_load(repo, wait = False, memory_mode = "auto", **kw)
            q = time.time()
            while time.time() - q < 120 and not any(int((f.read_text().split("\n")[-2:-1] or ["0 0 0"])[0].split()[2]) > 3 * 2**30 for f in md.glob("mem_*.txt")): time.sleep(0.05)
            x["copy_after"] = round(time.time() - t, 2); u = time.time(); x["promised_at_stop"] = pc()[1]; c.video_unload(); x["stop_s"] = round(time.time() - u, 2); 
            for _ in range(80):
                if pc()[1] < x["before"][1] + 8: break
                time.sleep(0.25)
            x["given_back_s"] = round(time.time() - u, 2); x["promised_after_stop"] = pc()[1]; time.sleep(2)
        t = time.time(); c.video_load(repo, timeout = 3000, poll = 0.1, memory_mode = "auto", **kw); u = time.time(); x["load_s"] = round(u - t, 2); x["load_at"] = [round(t, 2), round(u, 2)]; x["pc_load"] = w.span(t, u)
        s = c.video_status(); x["model_load_s"] = s.get("model_load_s"); x["optims"] = s.get("speed_optims"); x["log"] = [q[:300] for q in re.findall(r'"event": "([^"]*(?:safetensors reader|fast_upload|encoder loads after|started the Gemma|encoder ready)[^"]*)"', log())] + [l for l in log().splitlines() if l.startswith("R35G")]; m = re.findall(r"encoder ready (\{.*?\})\"?\}?$", log(), re.M); x["encoder"] = (m or [None])[-1]
        print(name, "LOAD", x["load_s"], x["pc_load"], x["encoder"], x["log"], flush = True); save()
        if clip:
            t = time.time(); c.video_generate(PROMPT, width = size[0], height = size[1], num_frames = size[2], seed = 1234, steps = 4); ph = []
            while True:
                q = c.video_generate_progress(timeout = 300)
                if not ph or ph[-1][0] != q.get("phase"): ph.append((q.get("phase"), round(time.time() - t, 2)))
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 1500 or srv.poll() is not None: raise RuntimeError("clip timeout or server gone")
                time.sleep(0.2)
            x["clip_s"] = round(time.time() - t, 1); x["phases"] = ph; x["pc_clip"] = w.span(t, time.time())
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            b = c.video_file(q["video"]["id"]); (O / f"{name}.mp4").write_bytes(b); x["clip_sha"] = hashlib.sha256(b).hexdigest()[:16]; print(name, "CLIP", x["clip_s"], x["clip_sha"], flush = True); save()
        if clip and model not in BUILT:  # the kernels of the first clip are built beside it: wait until that is over
            k = time.time(); BUILT.add(model)
            while time.time() - k < 400:
                s = log(); m = re.findall(r"prebuilding (\d+) conv3d variants", s); d = re.findall(r"prebuild child: \[(\d+)/(\d+)\]", s)
                if not m or (d and d[-1][0] == d[-1][1]): break
                time.sleep(3)
            time.sleep(15); x["build_wait_s"] = round(time.time() - k, 1)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
        else: srv.kill()
        srv.wait(60); w.end(); L = [l for l in log().splitlines() if "assword" not in l and pw not in l]
        (O / f"server_{name}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        for f in md.glob("mem_*.txt"): shutil.copy(f, O / f"{name}_{f.name}")
        x["server_pid"] = srv.pid
        if x.get("error"): print("ERROR", name, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(8)


try:
    NAMES = trees(); r["pc"] = pc(); r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True)
    for n, q in enumerate(a.plan.split(",")): f = q.split(":"); serve(n, f[0], f[1], f[2], len(f) > 3)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
