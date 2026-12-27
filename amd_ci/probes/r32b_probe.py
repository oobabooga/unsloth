#!/usr/bin/env python3
"""Pictures on an installation without PyTorch on integrated graphics: where the engine keeps the weights, how long a picture takes. Head state only."""
import argparse, base64, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "zimage"); p.add_argument("--budget", type = float, default = 150)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); WIN = os.name == "nt"; R = {"state": a.state, "plan": a.plan, "steps": {}}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "r32b"; home = W / "studio"; home.mkdir(parents = True, exist_ok = True); (W / "home").mkdir(exist_ok = True); ART = out.parent / "r32b"; ART.mkdir(exist_ok = True)
ROOT = Path(os.path.abspath(a.checkout)); BE = ROOT / "studio" / "backend"; pw = "r32b-" + secrets.token_hex(8); API = "/api/inference"
env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD", "PYTHONPATH", "VIRTUAL_ENV", "HSA_", "HIP_VISIBLE"))}
env.update(UNSLOTH_STUDIO_HOME = str(home), HF_HOME = str(W / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_SKIP_AUTOSTART = "1", LOG_LEVEL = "DEBUG")
if not WIN: env["HOME"] = str(W / "home")
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
class Err(RuntimeError): pass
def req(m, path, body = None, raw = False, timeout = 120, headers = None, data = None):
    h = {**({"Authorization": f"Bearer {S['tok']}"} if S.get("tok") else {}), **({"Content-Type": "application/json"} if body is not None else {}), **(headers or {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{S['port']}{path}", data = json.dumps(body).encode() if body is not None else data, method = m, headers = h), timeout = timeout) as r: b = r.read()
    except urllib.error.HTTPError as e:
        t = e.read().decode("utf-8", "replace")
        if e.code == 401 and S.get("tok") and "login" not in path: S.pop("tok"); login(); return req(m, path, body, raw, timeout, headers, data)
        raise Err(f"{m} {path} HTTP {e.code}: {t[:900]}") from None
    return b if raw else (json.loads(b) if b else None)
def login(): S["tok"] = req("POST", "/api/auth/login", {"username": "unsloth", "password": pw})["access_token"]
S = {}; M = {}
def engines():
    import subprocess as sp
    o = []
    if WIN:
        t = sp.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process -Filter \"Name like 'sd-%'\" | Select-Object ProcessId,Name,PrivatePageCount,WorkingSetSize,CommandLine | ConvertTo-Json -Compress"], capture_output = True, text = True, timeout = 60).stdout.strip()
        v = json.loads(t) if t else []
        for q in v if isinstance(v, list) else [v]: o.append({"pid": q["ProcessId"], "name": q["Name"], "ws_mib": int(q["WorkingSetSize"]) >> 20, "private_mib": int(q["PrivatePageCount"]) >> 20, "argv": q.get("CommandLine") or ""})
    else:
        for d in Path("/proc").iterdir():
            if not d.name.isdigit(): continue
            try:
                c = (d / "cmdline").read_bytes().split(b"\0")
                if not Path(c[0].decode()).name.startswith("sd-") or str(W) not in c[0].decode(): continue
                s = (d / "status").read_text(); o.append({"pid": int(d.name), "name": Path(c[0].decode()).name, "rss_mib": int(re.search(r"VmRSS:\s+(\d+)", s)[1]) >> 10, "anon_mib": int(re.search(r"RssAnon:\s+(\d+)", s)[1]) >> 10, "argv": " ".join(x.decode() for x in c)})
            except Exception: continue
    for q in o: q["argv"] = re.sub(r"[^\s\"]*[/\\]([^/\\\s\"]+)", r"\1", q["argv"])[:1400]
    return o
def gpu():
    r = {}
    if WIN: return r
    for f in Path("/sys/class/drm").glob("card*/device/mem_info_*_used"): r[f.name.replace("mem_info_", "")] = int(f.read_text()) >> 20
    r["avail_mib"] = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) >> 10
    return r
def step(name, f):
    if (time.time() - T0) / 60 > a.budget: R["steps"][name] = {"error": "no time left"}; save(); return None
    t = time.time(); v = R["steps"][name] = {}
    try: x = f(); v.update(x if isinstance(x, dict) else {"value": x})
    except Exception as e: v["error"] = f"{type(e).__name__}: {str(e)[:1500]}"; v["at"] = traceback.format_exc()[-300:] if not isinstance(e, Err) else ""
    v["s"] = round(time.time() - t, 1)
    try: v["mem"] = {**gpu(), "engines": engines()}
    except Exception as e: v["mem"] = repr(e)[:200]
    say(name, json.dumps(v)[:1800]); save(); return v
def start(**extra):
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); S["port"] = s.getsockname()[1]
    n = S["n"] = S.get("n", 0) + 1; S["log"] = W / f"server{n}.log"; S.pop("tok", None)
    S["q"] = subprocess.Popen([str(PY), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(S["port"])], cwd = BE, env = {**env, **({"UNSLOTH_STUDIO_PASSWORD": pw} if n == 1 else {}), **extra}, stdout = open(S["log"], "wb"), stderr = subprocess.STDOUT, start_new_session = not WIN)
    for _ in range(240):
        if S["q"].poll() is not None: raise RuntimeError(f"server ended {S['q'].returncode}: " + S["log"].read_text("utf-8", "replace")[-900:])
        try: h = req("GET", "/api/health", timeout = 5); break
        except (OSError, Err): time.sleep(1)
    login(); return {"health": h}
def stop():
    q = S.get("q")
    if q is None or q.poll() is not None: return
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(q.pid)], capture_output = True)
    else: os.killpg(q.pid, signal.SIGTERM)
    try: q.wait(60)
    except Exception: q.kill()
def load(body, limit = 5400):
    for i in range(6):
        t = time.time(); seen = []; req("POST", f"{API}/images/load", body, timeout = 600)
        while True:
            g = req("GET", f"{API}/images/load-progress"); ph = g.get("phase"); k = (ph, round((g.get("fraction") or 0), 1))
            if not seen or seen[-1][1:] != list(k): seen.append([round(time.time() - t), *k])
            if ph == "error": break
            if ph in ("ready", None):
                s = req("GET", f"{API}/images/status")
                if s.get("loaded"): M["st"] = s; return {"progress": seen[-14:], "status": {k: v for k, v in s.items() if k in ("engine", "device", "family", "gguf_filename", "workflows", "generation_defaults", "conditioning", "repo_id")}}
                if ph is None and time.time() - t > 60: raise Err(f"load ended without a model: {json.dumps(s)[:900]}")
            if time.time() - t > limit: raise Err("load too slow " + json.dumps(g)[:500])
            time.sleep(1)
        e = str(g.get("error")); R.setdefault("load_errors", []).append(e[:900]); say("load error", e[:500])
        if not re.search(r"github|installed or started|rate|connect|timed out", e, re.I): raise Err(e[:1500])
        time.sleep(100)
    raise Err(e[:1500])
MODELS = {"klein3": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q6_K.gguf"), "zimage": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), "klein2": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf")}
P = ["a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", "a small coffee shop with a wooden sign that says \"GOOD MORNING\", a bicycle leaning on the wall, watercolor illustration", "portrait of an elderly fisherman with a knitted cap holding a coffee mug with both hands, overcast harbour behind him"]
HOOK = '''

_R32B_OWN = os.environ.get("R32B_OWN")
if _R32B_OWN is not None:
    _igpu_reserved_mib = lambda: int(_R32B_OWN)
if os.environ.get("R32B_TECPU"):
    _r32b_shared = _shared_gpu_flags
    _shared_gpu_flags = lambda files, binary, device, *a, **k: _SHARED_GPU_FLAGS if device == "vulkan" else _r32b_shared(files, binary, device, *a, **k)
'''
ENVS = {"main": {"R32B_OWN": "0"}, "own": {"R32B_OWN": str(96 << 10)}, "tecpu": {"R32B_OWN": str(96 << 10), "R32B_TECPU": "1"}, "asis": {}}
low = {}
def watch():
    import re as r
    while True:
        try:
            m = {"avail": 1 << 60}
            if WIN:
                import ctypes
                class MS(ctypes.Structure): _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(n, ctypes.c_ulonglong) for n in "tp ap tpf apf tv av ae".split()]
                s = MS(); s.l = ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)); m["avail"] = s.ap >> 20; m["commit_free"] = s.apf >> 20
            else:
                m = {"avail": gpu()["avail_mib"]}
                for k, v in gpu().items():
                    if k != "avail_mib": low["peak_" + k] = max(low.get("peak_" + k, 0), v)
            for k, v in m.items(): low["low_" + k] = min(low.get("low_" + k, 1 << 60), v)
        except Exception as e: low["watch_error"] = repr(e)
        time.sleep(0.5)
def pic(n, arm, size, i, steps = None):
    d = M["st"].get("generation_defaults") or {}; b = {"prompt": P[i], "width": size, "height": size, "seed": 42 + i, "enhance_prompt": False, **{k: d[k] for k in ("steps", "guidance") if d.get(k) is not None}, **({"steps": steps} if steps else {})}
    low.clear(); t = time.time(); r = req("POST", f"{API}/images/generate", b, timeout = 2400)["images"][0]; s = round(time.time() - t, 2)
    (ART / f"{n}_{arm}_{size}_{i}.png").write_bytes(req("GET", f"{API}/images/gallery/{r['id']}/file", raw = True, timeout = 300)); return {"make_s": s, "steps": r.get("steps"), "low": dict(low)}
def arm(n, name, model):
    R.setdefault("arms", []).append([n, name]); k = f"{n}_{name}"; repo, f = MODELS[model]
    v = step(f"{k}_server", lambda: start(**ENVS[name]))
    if v and v.get("error"): stop(); return
    if n == 1: step("hardware", lambda: {"info": str(req("GET", "/api/system/hardware"))[:1500], "system": str(req("GET", "/api/system"))[:1500]})
    v = step(f"{k}_load", lambda: load({"model_path": repo, "gguf_filename": f, "model_kind": "gguf"}))
    if v and not v.get("error"):
        step(f"{k}_512_0", lambda: pic(n, name, 512, 0))
        for i in (0, 1, 2): step(f"{k}_1024_{i}", lambda: pic(n, name, 1024, i))
        if n <= 3: step(f"{k}_2048_0", lambda: pic(n, name, 2048, 0, 4))
    stop(); time.sleep(4)
try:
    t = time.time(); L = out.parent / "r32b_install.log"
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "install.ps1")] if WIN else ["bash", str(ROOT / "install.sh")]
    with open(L, "wb") as f: rc = subprocess.run([*cmd, "--local", "--no-torch", "--skip-autostart", "--no-rollback"], cwd = ROOT, env = env, stdout = f, stderr = subprocess.STDOUT, timeout = 2700).returncode
    R["install"] = {"rc": rc, "s": round(time.time() - t), "tail": L.read_text("utf-8", "replace").splitlines()[-12:]}; say("install", R["install"]); save()
    PY = home / "unsloth_studio" / ("Scripts/python.exe" if WIN else "bin/python")
    x = subprocess.run([str(PY), "-I", "-c", "import importlib.util as u, av, json; print(json.dumps([bool(u.find_spec('torch')), bool(u.find_spec('diffusers')), av.__version__]))"], capture_output = True, text = True); say(x.stdout, x.stderr[-500:]); R["packages"] = json.loads(x.stdout.strip().splitlines()[-1]); R["torch"] = R["packages"][0]; save()
    import hubpin_r32b as hubpin; env["HF_ENDPOINT"] = hubpin.start(); say("hub", env["HF_ENDPOINT"])
    q = BE / "core/inference/sd_cpp_backend.py"; t = q.read_text(encoding = "utf-8")
    if "_R32B_OWN" not in t: q.write_text(t + HOOK, encoding = "utf-8")
    threading.Thread(target = watch, daemon = True).start()
    model, _, arms = a.plan.partition(":")
    for n, name in enumerate((arms or "main,own,tecpu,own,main").split(","), 1): arm(n, name, model)
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-1800:]; print(R["error"], flush = True)
try: stop()
except Exception as e: say("stop", repr(e))
KEEP = re.compile(r"image|sd_cpp|sd\.cpp|sd-server|sd-cli|native|Traceback|Error|ERROR|WARN|stable-diffusion|get_learned|sampling|decod|buffer|vulkan|params", re.I)
for f in sorted(W.glob("server*.log")):
    t = [l[:900] for l in f.read_text("utf-8", "replace").splitlines() if pw not in l and "assword" not in l]; (ART / f.name).write_text("\n".join(l for l in t if KEEP.search(l) and "generate-progress" not in l and "load-progress" not in l)[-900000:] + "\n--- tail ---\n" + "\n".join(t[-80:]), encoding = "utf-8")
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
