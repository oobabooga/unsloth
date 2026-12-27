#!/usr/bin/env python3
"""Radeon 8060S, Windows: how long LTX-2.5 takes to load with the files of two trees, one server per start.
--plan ARM:MODE[:CLIP],... ARM = main or patch; MODE = page (Video page open 10 s before Load), once (Load at once), stop (page, Load, stopped while the text encoder is copied, then loaded again), tight (page, with so much promised memory held that main just loads)."""
import argparse, ctypes, hashlib, json, mmap, os, re, secrets, shutil, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r34z"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 40); p.add_argument("--spare", type = float, default = 4); p.add_argument("--model", default = "Lightricks/LTX-2.5-Diffusers")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r34zw"; tmp.mkdir(parents = True, exist_ok = True); O = out.parent / "r34z"; O.mkdir(exist_ok = True); PF = tmp / "pw.txt"; NEW = not PF.exists(); NEW and PF.write_text("r34z-" + secrets.token_hex(8)); pw = PF.read_text()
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
            t = sys.modules.get("torch")
            if t is None or not t.cuda.is_initialized(): continue
            f = f or open(os.path.join(os.environ["R34Z_MEM"], "mem_%d.txt" % os.getpid()), "a", buffering = 1)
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
    def __init__(self, path): super().__init__(daemon = True); self.f = open(path, "w"); self.rows = []; self.on = True; self.pid = None; self.low = None; self.stopped = False; self.start()
    def run(self):
        while self.on:
            v = (round(time.time(), 2), *pc()); self.rows.append(v); self.low = (self.low or v[0]) if os.name == "nt" and v[1] < 2 else None
            if self.low and v[0] - self.low > 30 and self.pid and not self.stopped: self.stopped = True; print("STOP RULE: under 2 GiB of RAM free for 30 s", flush = True); subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
            self.f.write(" ".join(map(str, v)) + "\n"); time.sleep(0.1)
    def span(self, t, u):
        q = [v for v in self.rows if t <= v[0] <= u]; return {"min_free_ram": min(v[1] for v in q), "max_promised": max(v[2] for v in q), "limit": q[-1][3]} if q else None
    def end(self): self.on = False; self.join(); self.f.close()


def trees():
    """arms/patch = the checkout's own changed files, arms/main = the same with the change taken back."""
    d = H.parent.parent / "patches" / "r34z.diff"; names = [x for x in re.findall(r"^\+\+\+ b/(\S+)$", d.read_text(encoding = "utf-8"), re.M) if "/tests/" not in x]; root = be.parent.parent
    for arm in ("main", "patch"):
        for f in names: q = tmp / "arms" / arm / f; q.parent.mkdir(parents = True, exist_ok = True); shutil.copyfile(root / f, q)
    subprocess.run(["git", "apply", "-R", "--exclude=*/tests/*", str(d)], cwd = tmp / "arms" / "main", check = True, env = dict(os.environ, GIT_CEILING_DIRECTORIES = str(tmp / "arms")))
    if any((tmp / "arms/main" / f).read_bytes() == (tmp / "arms/patch" / f).read_bytes() for f in names): raise RuntimeError("the two trees are the same")
    return names


def put(arm):
    """The files of one tree into the checkout, their digests as proof."""
    d = {}
    for f in NAMES: q = be.parent.parent / f; shutil.copyfile(tmp / "arms" / arm / f, q); os.utime(q); d[f.rsplit("/", 1)[-1]] = hashlib.sha256(q.read_bytes()).hexdigest()[:12]
    return d


def serve(n, arm, mode, clip):
    from studio_client import StudioClient
    name = f"{n}_{arm}_{mode}"; x = {"name": name, "arm": arm, "mode": mode}; r["runs"].append(x); save()
    if (time.time() - T0) / 60 > a.lim: x["cut"] = True; save(); return
    x["files"] = put(arm); lp = tmp / f"server_{name}.log"; md = tmp / f"mem_{name}"; md.mkdir(exist_ok = True); (md / "sitecustomize.py").write_text(MEM, encoding = "utf-8")
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = os.pathsep.join((str(be), str(md))), R34Z_MEM = str(md), **({"UNSLOTH_STUDIO_PASSWORD": pw} if NEW and not n else {}))
    held = []
    if mode == "tight":  # page file backed memory counts as promised once it is asked for, and takes no RAM until it is written
        own = max(y["pc_load"]["max_promised"] for y in r["runs"] if y["arm"] == "main" and y["mode"] == "page" and y.get("pc_load")); gib = int(pc()[2] - own - a.spare); x["held_gib"] = gib
        held = [mmap.mmap(-1, 2**30) for _ in range(max(0, gib))]
    x["before"] = pc(); w = Watch(O / f"{name}_pc.txt")
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT)
    w.pid = srv.pid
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
            t = time.time(); x["stop_request_at"] = t; c.video_load(a.model, wait = False, memory_mode = "auto")
            while "encoder worker (pid" not in log() and time.time() - t < 120: time.sleep(0.05)
            q = time.time(); x["worker_after"] = round(q - t, 2)
            while time.time() - q < 60:  # the encoder process has taken its first GiB: the copy is running
                g = [f for f in md.glob("mem_*.txt") if f.name != f"mem_{srv.pid}.txt"]
                if any(int((f.read_text().split("\n")[-2:-1] or ["0 0 0"])[0].split()[2]) > 2**30 for f in g): break
                time.sleep(0.05)
            x["copy_after"] = round(time.time() - t, 2); u = time.time(); x["promised_at_stop"] = pc()[1]; c.video_unload(); x["stop_s"] = round(time.time() - u, 2); 
            for _ in range(80):
                if pc()[1] < x["before"][1] + 8: break
                time.sleep(0.25)
            x["given_back_s"] = round(time.time() - u, 2); x["promised_after_stop"] = pc()[1]; time.sleep(2)
        t = time.time(); c.video_load(a.model, timeout = 3000, poll = 0.1, memory_mode = "auto"); u = time.time(); x["load_s"] = round(u - t, 2); x["load_at"] = [round(t, 2), round(u, 2)]; x["pc_load"] = w.span(t, u); x["limit_before_after"] = [w.span(t - 1, t + 0.2)["limit"], pc()[2]]
        s = c.video_status(); x["model_load_s"] = s.get("model_load_s"); x["optims"] = s.get("speed_optims"); m = re.findall(r"encoder ready (\{.*?\})\"?\}?$", log(), re.M); x["encoder"] = (m or [None])[-1]
        print(name, "LOAD", x["load_s"], x["pc_load"], x["encoder"], flush = True); save()
        if clip:
            t = time.time(); c.video_generate(PROMPT, width = 1280, height = 704, num_frames = 121, seed = 1234, steps = 3); ph = []
            while True:
                q = c.video_generate_progress(timeout = 300)
                if not ph or ph[-1][0] != q.get("phase"): ph.append((q.get("phase"), round(time.time() - t, 2)))
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t > 1500 or srv.poll() is not None: raise RuntimeError("clip timeout or server gone")
                time.sleep(0.2)
            x["clip_s"] = round(time.time() - t, 1); x["phases"] = ph; x["pc_clip"] = w.span(t, time.time())
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            b = c.video_file(q["video"]["id"]); (O / f"{name}.mp4").write_bytes(b); x["clip_sha"] = hashlib.sha256(b).hexdigest()[:16]; print(name, "CLIP", x["clip_s"], x["clip_sha"], flush = True); save()
        if n == 0:  # the kernels of the first clip are built beside it: wait until that is over
            k = time.time()
            while time.time() - k < 420:
                s = log(); m = re.findall(r"prebuilding (\d+) conv3d variants", s); d = re.findall(r"prebuild child: \[(\d+)/(\d+)\]", s)
                if not m or (d and d[-1][0] == d[-1][1]): break
                time.sleep(3)
            time.sleep(15); x["build_wait_s"] = round(time.time() - k, 1)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
        else: srv.kill()
        srv.wait(60); w.end(); [m.close() for m in held]; x["stop_rule"] = w.stopped; L = [l for l in log().splitlines() if "assword" not in l and pw not in l]
        (O / f"server_{name}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        for f in md.glob("mem_*.txt"): shutil.copy(f, O / f"{name}_{f.name}")
        x["server_pid"] = srv.pid
        if x.get("error"): print("ERROR", name, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(8)


try:
    NAMES = trees(); r["pc"] = pc(); r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True)
    for n, q in enumerate(a.plan.split(",")): f = q.split(":"); serve(n, f[0], f[1], len(f) > 2)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); r["pc_end"] = pc(); save(); print("done", r["min"], "min", r.get("error"))
