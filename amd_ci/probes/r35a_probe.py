#!/usr/bin/env python3
"""Radeon 8060S: MiniMax-H3-Image with the 16-bit and with the INT8 attention, one server per arm. --plan ARM:PICTURES,... ARM = main or on; PICTURES of a b (2048 px) e (an edit)."""
import argparse, base64, ctypes, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r35a"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 40); p.add_argument("--model", default = "MiniMaxAI/MiniMax-H3-Image")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r35aw"; tmp.mkdir(parents = True, exist_ok = True); O = out.parent / "r35a"; O.mkdir(exist_ok = True); pw = "r35a-" + secrets.token_hex(8)
be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; uh = tmp / "user" / "studio"; uh.mkdir(parents = True, exist_ok = True)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(uh))
MEM = '''# this process's own graphics memory, 10 times a second: time, allocated, reserved
import os, sys, threading, time
def _w():
    f = None
    while True:
        time.sleep(0.1)
        try:
            t = sys.modules.get("torch")
            if t is None or not t.cuda.is_initialized(): continue
            f = f or open(os.path.join(os.environ["R35A_MEM"], "mem_%d.txt" % os.getpid()), "a", buffering = 1)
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
    if os.name != "nt": m = {l.split(":")[0]: int(l.split()[1]) / 2**20 for l in open("/proc/meminfo")}; return round(m["MemAvailable"], 2), round(m["Committed_AS"], 2), round(m["CommitLimit"], 2)
    s = Status(); s.length = ctypes.sizeof(s); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); return tuple(round(x / 2**30, 2) for x in (s.avail, s.page_total - s.page_avail, s.page_total))


class Watch(threading.Thread):
    def __init__(self, path): super().__init__(daemon = True); self.f = open(path, "w"); self.rows = []; self.on = True; self.start()
    def run(self):
        while self.on:
            v = (round(time.time(), 2), *pc()); self.rows.append(v); self.f.write(" ".join(map(str, v)) + "\n"); time.sleep(0.1)
    def span(self, t, u):
        q = [v for v in self.rows if t <= v[0] <= u]; return {"min_free_ram": min(v[1] for v in q), "max_promised": max(v[2] for v in q), "limit": q[-1][3]} if q else None
    def end(self): self.on = False; self.join(); self.f.close()


ON = {"main": {"UNSLOTH_H3_IMAGE_GFX1151_WIN_RACE": "0"}, "on": {"UNSLOTH_H3_IMAGE_GFX1151_WIN_RACE": "1"}} if os.name == "nt" else {"main": {"UNSLOTH_H3_IMAGE_GFX1151_RACE": "0"}, "on": {}}
PICS = {"a": ("a baker lifts a tray of warm bread out of a stone oven and smiles, flour on the apron, a wooden kitchen", 101), "b": ("a small harbour town at dusk, fishing boats, wet cobblestones, a shop sign that reads FRESH FISH", 202), "e": ("make the mug bright yellow, keep everything else", 303)}


def picture(c, x, k, name):
    text, seed = PICS[k]; y = {"k": k}; x["pics"].append(y); seen = []; on = [True]; t = time.time()
    f = dict(width = 2048, height = 2048) if k != "e" else dict(init_image = "data:image/jpeg;base64," + base64.b64encode((H / "mug.jpg").read_bytes()).decode(), workflow = "edit")
    def watch():
        while on[0]:
            try: q = c.images_generate_progress(); v = (q.get("phase"), q.get("step")); (not seen or tuple(seen[-1][1:]) != v) and seen.append([round(time.time() - t, 2), *v])
            except Exception: pass
            time.sleep(0.05)
    w = threading.Thread(target = watch, daemon = True); w.start()
    try: g = c.images_generate(text, timeout = 2400, seed = seed, steps = 6, batch_size = 1, enhance_prompt = False, **f)["images"][0]; y["s"] = round(time.time() - t, 2); d = c.images_file(g["id"]); (O / f"{name}_{k}.png").write_bytes(d); y["sha"] = hashlib.sha256(d).hexdigest()[:16]
    finally: on[0] = False; w.join(5)
    y["progress"] = seen; q = {}
    for v in seen:
        if v[2]: q.setdefault(v[2], v[0])
    z = [q[n] for n in sorted(q)]; y["step_s"] = [round(v - u, 2) for u, v in zip(z, z[1:])]; y["pc"] = WATCH[0].span(t, time.time()); print(name, k, y["s"], y["step_s"], y["pc"], flush = True); save()


WATCH = [None]
def serve(n, arm, pics):
    from studio_client import StudioClient
    name = f"{n}_{arm}"; x = {"name": name, "arm": arm, "pics": []}; r["runs"].append(x); save()
    if (time.time() - T0) / 60 > a.lim: x["cut"] = True; save(); return
    lp = tmp / f"server_{name}.log"; md = tmp / f"mem_{name}"; md.mkdir(exist_ok = True); (md / "sitecustomize.py").write_text(MEM, encoding = "utf-8")
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, **ON[arm], HF_ENDPOINT = hubpin.start(), PYTHONPATH = os.pathsep.join((str(be), str(md))), R35A_MEM = str(md), **({} if n else {"UNSLOTH_STUDIO_PASSWORD": pw}), **({} if os.name == "nt" else {"HOME": str(uh.parent), "XDG_CACHE_HOME": str(uh.parent / ".cache")}))
    WATCH[0] = w = Watch(O / f"{name}_pc.txt"); srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if os.name == "nt" else {"start_new_session": True}))
    log = lambda: lp.read_text(encoding = "utf-8", errors = "replace")
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.1)
        c.login(); t = time.time(); c.images_load(a.model, timeout = 3000, poll = 0.2, memory_mode = "auto"); x["load_s"] = round(time.time() - t, 1); s = c.images_status(); x["int8_attention"] = (s.get("resolved") or {}).get("int8_attention"); x["quant"] = s.get("transformer_quant"); print(name, "LOAD", x["load_s"], x["int8_attention"], *[l[:300] for l in log().splitlines() if "int8_attention" in l or "attention" in l and "native" in l][-4:], sep = "\n", flush = True); save()
        for k in pics: picture(c, x, k, name)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
        elif srv.poll() is None: os.killpg(srv.pid, signal.SIGKILL)
        srv.wait(60); w.end(); L = [l for l in log().splitlines() if "assword" not in l and pw not in l]
        (O / f"server_{name}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        g = [tuple(map(int, l.split()[1:])) for f in md.glob("mem_*.txt") for l in f.read_text().splitlines() if len(l.split()) == 3]; x["own_peak_gib"] = [round(max(v[i] for v in g) / 2**30, 2) for i in (0, 1)] if g else None
        if x.get("error"): print("ERROR", name, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(8)


try:
    if os.name != "nt": os.environ.setdefault("HUBPIN_MIRROR", os.environ.get("HF_ENDPOINT", ""))
    r["pc"] = pc(); r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True)
    for n, q in enumerate(a.plan.split(",")): f = q.split(":"); serve(n, f[0], f[1])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
