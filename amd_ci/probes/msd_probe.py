#!/usr/bin/env python3
"""A real clip on an installation without PyTorch: the checkout's own installer, Studio's server, the routes the Video page uses. Head state only."""
import argparse, base64, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent / "msd"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "wan5"); p.add_argument("--budget", type = float, default = 150)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); WIN = os.name == "nt"; R = {"state": a.state, "plan": a.plan, "steps": {}}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "msd"; home = W / "studio"; home.mkdir(parents = True, exist_ok = True); (W / "home").mkdir(exist_ok = True); ART = out.parent / "msd"; ART.mkdir(exist_ok = True)
ROOT = Path(os.path.abspath(a.checkout)); BE = ROOT / "studio" / "backend"; pw = "msd-" + secrets.token_hex(8); API = "/api/inference"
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
        t = time.time(); seen = []; req("POST", f"{API}/video/load", body, timeout = 600)
        while True:
            g = req("GET", f"{API}/video/load-progress"); ph = g.get("phase"); k = (ph, round((g.get("fraction") or 0), 1))
            if not seen or seen[-1][1:] != list(k): seen.append([round(time.time() - t), *k])
            if ph == "error": break
            if ph in ("ready", None):
                s = req("GET", f"{API}/video/status")
                if s.get("loaded"): M["st"] = s; return {"progress": seen[-14:], "status": {k: v for k, v in s.items() if k in ("engine", "device", "family", "gguf_filename", "dtype", "offload_policy", "memory_mode", "vae_tiling", "supports_first_frame", "supports_last_frame", "has_audio", "supports_audio", "generation_defaults", "defaults", "supported_families", "resident_memory")} | {"keys": sorted(s)}}
                if ph is None and time.time() - t > 60: raise Err(f"load ended without a model: {json.dumps(s)[:900]}")
            if time.time() - t > limit: raise Err("load too slow " + json.dumps(g)[:500])
            time.sleep(1)
        e = str(g.get("error")); R.setdefault("load_errors", []).append(e[:900]); say("load error", e[:500])
        if not re.search(r"github|installed or started|rate|connect|timed out", e, re.I): raise Err(e[:1500])
        time.sleep(100)
    raise Err(e[:1500])
def clip(name, stop_at = None, limit = 3600, **b):
    b = {"seed": 42, **b}; t = time.time(); first = req("POST", f"{API}/video/generate", b, timeout = 300); seen = []; pv = set(); step1 = None; ph0 = None
    while True:
        g = req("GET", f"{API}/video/generate-progress"); k = [g.get("phase"), g.get("step")]
        if g.get("preview") and g.get("preview_seq") not in pv: pv.add(g.get("preview_seq")); PREV[name] = g["preview"]
        if not seen or seen[-1][1:3] != k: seen.append([round(time.time() - t, 1), *k, g.get("total_steps") or g.get("total"), round(g["eta_seconds"]) if g.get("eta_seconds") else None])
        if stop_at is not None and g.get("active") and (g.get("step") or 0) >= stop_at:
            t1 = time.time(); c = req("POST", f"{API}/video/generate/cancel"); 
            while req("GET", f"{API}/video/generate-progress").get("active") and time.time() - t1 < 120: time.sleep(0.2)
            z = req("GET", f"{API}/video/generate-progress"); return {"cancel": c, "idle_after_s": round(time.time() - t1, 1), "end": {k: z.get(k) for k in ("phase", "error", "active")}, "progress": seen}
        if not g.get("active"):
            if g.get("phase") == "completed" and g.get("video"): break
            if g.get("phase") == "failed" or g.get("error"): raise Err(f"{g.get('error')} ; progress {seen[-6:]}")
        if time.time() - t > limit: req("POST", f"{API}/video/generate/cancel"); raise Err(f"clip slower than {limit} s; progress {seen[-6:]}")
        time.sleep(0.3)
    sec = round(time.time() - t, 1); v = g["video"]; M[name] = v["id"]; f = ART / f"{name}.mp4"; f.write_bytes(req("GET", f"{API}/video/gallery/{v['id']}/file", raw = True, timeout = 300))
    if name in PREV:
        try: h, d = PREV[name].split(",", 1); (ART / f"{name}_preview.{'webp' if 'webp' in h else 'png'}").write_bytes(base64.b64decode(d))
        except Exception: pass
    x = subprocess.run([str(PY), "-I", str(H / "look.py"), str(f), str(ART / f"{name}.png")], capture_output = True, text = True, encoding = "utf-8", timeout = 600); m = re.search(r"^LOOK (.*)$", x.stdout, re.M)
    return {"clip_s": sec, "clip": json.loads(m[1]) if m else {"look_error": (x.stdout + x.stderr)[-900:]}, "record": {k: q for k, q in v.items() if k not in ("prompt",) and not str(q).startswith("data:")}, "previews": len(pv), "progress": seen if len(seen) < 45 else seen[:22] + seen[-22:]}
PREV = {}
def frame(vid, at): return "data:image/png;base64," + base64.b64encode(req("GET", f"{API}/video/gallery/{M[vid]}/frame?at={at}", raw = True)).decode()
def settings(name):
    b = secrets.token_hex(12); d = (f"--{b}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"x.mp4\"\r\nContent-Type: video/mp4\r\n\r\n").encode() + (ART / f"{name}.mp4").read_bytes() + f"\r\n--{b}--\r\n".encode()
    return req("POST", f"{API}/video/read-settings", data = d, headers = {"Content-Type": f"multipart/form-data; boundary={b}"})
def kill_engine():
    e = engines()
    for q in e:
        if WIN: subprocess.run(["taskkill", "/F", "/PID", str(q["pid"])], capture_output = True)
        else: os.kill(q["pid"], signal.SIGKILL)
    time.sleep(2); return {"killed": [q["pid"] for q in e], "status": req("GET", f"{API}/video/status").get("loaded")}
SEA = "Ocean waves crash against dark rocks at sunset while seagulls fly past, slow aerial shot"; CAR = "A red vintage car drives along a winding mountain road, autumn trees, tracking shot"
PLANS = {
 "wan5": dict(body = dict(model_path = "unsloth/Wan2.2-TI2V-5B-GGUF", model_kind = "gguf"), small = dict(width = 1280, height = 704, num_frames = 25, steps = 8), big = dict(), start = True, end = False, full = True),
 "ltx25": dict(body = dict(model_path = "unsloth/LTX-2.5-GGUF", model_kind = "gguf"), small = dict(width = 768, height = 512, num_frames = 25), big = dict(), start = True, end = False),
 "h3": dict(body = dict(model_path = "unsloth/MiniMax-H3-GGUF", model_kind = "gguf"), small = dict(width = 864, height = 480, num_frames = 124, steps = 4), big = dict(), start = True, end = True),
 "ltx23": dict(body = dict(model_path = "unsloth/LTX-2.3-GGUF", model_kind = "gguf"), small = dict(width = 768, height = 512, num_frames = 25), big = dict(), start = True, end = True),
 "wan13": dict(body = dict(model_path = "samuelchristlie/Wan2.1-T2V-1.3B-GGUF", gguf_filename = "Wan2.1-T2V-1.3B-Q4_K_M.gguf", model_kind = "gguf"), small = dict(width = 832, height = 480, num_frames = 17, steps = 10), big = dict(), start = False, end = False),
 "a14b": dict(body = dict(model_path = "QuantStack/Wan2.2-T2V-A14B-GGUF", gguf_filename = "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q2_K.gguf", model_kind = "gguf"), small = dict(width = 832, height = 480, num_frames = 17, steps = 10), big = None, start = False, end = False),
}
def run(k):
    k, _, fast = k.partition("_"); P = PLANS[k]; s = P["small"]; n = lambda x: f"{k}_{x}"
    step(n("plan"), lambda: {q: z for q, z in req("POST", f"{API}/video/download-plan", P["body"], timeout = 300).items() if z not in (None, [], "")})
    v = step(n("load"), lambda: load(P["body"]))
    if not v or v.get("error"): return
    if fast:
        step(n("first"), lambda: clip(n("first"), prompt = SEA, **s)); step(n("default"), lambda: clip(n("default"), prompt = SEA, **P["big"])); step(n("engine_killed"), kill_engine); step(n("after_kill"), lambda: clip(n("after_kill"), prompt = SEA, **s)); step(n("unload"), lambda: {"loaded": req("POST", f"{API}/video/unload", {}, timeout = 300).get("loaded")}); return
    step(n("first"), lambda: clip(n("first"), prompt = SEA, **s)); step(n("again"), lambda: clip(n("again"), prompt = SEA, **s)); step(n("other"), lambda: clip(n("other"), prompt = CAR, **{**s, "seed": 7}))
    step(n("settings"), lambda: settings(n("first")))
    if P["start"] and n("first") in M: step(n("continue"), lambda: clip(n("continue"), prompt = SEA, first_frame = frame(n("first"), "last"), **s))
    if P["end"] and n("other") in M: step(n("first_last"), lambda: clip(n("first_last"), prompt = SEA, first_frame = frame(n("first"), "first"), last_frame = frame(n("first"), "last"), **s))
    step(n("stop"), lambda: clip(n("stop"), stop_at = 2, prompt = CAR, **s)); step(n("after_stop"), lambda: clip(n("after_stop"), prompt = SEA, **s))
    if P["big"] is not None: step(n("default"), lambda: clip(n("default"), prompt = SEA, **P["big"]))
    step(n("engine_killed"), kill_engine); step(n("after_kill"), lambda: clip(n("after_kill"), prompt = SEA, **s))
    if P.get("full"):
        step("chat_load", lambda: {"load": str(req("POST", f"{API}/load", {"model_path": "unsloth/gemma-3-270m-it-GGUF", "gguf_variant": "Q4_K_M", "max_seq_length": 2048}, timeout = 1200))[:600], "video": req("GET", f"{API}/video/status").get("loaded")})
        step("chat_unload", lambda: str(req("POST", f"{API}/unload", {"model_path": "unsloth/gemma-3-270m-it-GGUF"}, timeout = 120))[:300])
        step("reload", lambda: load(P["body"])); step("after_chat", lambda: clip(n("after_chat"), prompt = SEA, **s))
        step("idle_wait", lambda: (time.sleep(200), {})[1])
    step(n("unload"), lambda: {"loaded": req("POST", f"{API}/video/unload", {}, timeout = 300).get("loaded")}); 
    if P.get("full"):
        stop(); step("server_cli", lambda: {"ok": bool(start(UNSLOTH_H3_NATIVE_SERVER = "0"))}); step(n("load_cli"), lambda: load(P["body"])); step(n("cli_1"), lambda: clip(n("cli_1"), prompt = SEA, **s)); step(n("cli_2"), lambda: clip(n("cli_2"), prompt = SEA, **s)); step(n("cli_stop"), lambda: clip(n("cli_stop"), stop_at = 2, prompt = CAR, **s)); step(n("cli_continue"), lambda: clip(n("cli_continue"), prompt = SEA, first_frame = frame(n("cli_1"), "last"), **s)) if n("cli_1") in M else None
        step(n("tight_load"), lambda: load({**P["body"], "memory_mode": "low_vram"})); step(n("tight"), lambda: clip(n("tight"), prompt = SEA, **s))
try:
    t = time.time(); L = out.parent / "msd_install.log"
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ROOT / "install.ps1")] if WIN else ["bash", str(ROOT / "install.sh")]
    with open(L, "wb") as f: rc = subprocess.run([*cmd, "--local", "--no-torch", "--skip-autostart", "--no-rollback"], cwd = ROOT, env = env, stdout = f, stderr = subprocess.STDOUT, timeout = 2700).returncode
    R["install"] = {"rc": rc, "s": round(time.time() - t), "tail": L.read_text("utf-8", "replace").splitlines()[-12:]}; say("install", R["install"]); save()
    PY = home / "unsloth_studio" / ("Scripts/python.exe" if WIN else "bin/python")
    x = subprocess.run([str(PY), "-I", "-c", "import importlib.util as u, av, json; print(json.dumps([bool(u.find_spec('torch')), bool(u.find_spec('diffusers')), av.__version__]))"], capture_output = True, text = True); say(x.stdout, x.stderr[-500:]); R["packages"] = json.loads(x.stdout.strip().splitlines()[-1]); R["torch"] = R["packages"][0]; save()
    import hubpin; env["HF_ENDPOINT"] = hubpin.start(); say("hub", env["HF_ENDPOINT"])
    step("server", start); R["hardware"] = {q: z for q, z in R["steps"]["server"].get("health", {}).items() if "video" in q or "device" in q or "torch" in q or "gpu" in q}
    step("hardware", lambda: {"info": str(req("GET", "/api/system/hardware"))[:1500]})
    for k in a.plan.split("+"):
        run(k)
        if len(a.plan.split("+")) > 1: shutil.rmtree(W / "hf" / "hub", ignore_errors = True)
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-1800:]; print(R["error"], flush = True)
try: stop()
except Exception as e: say("stop", repr(e))
KEEP = re.compile(r"video|sd_cpp|sd\.cpp|sd-server|sd-cli|native|Traceback|Error|ERROR|WARN|stable-diffusion", re.I)
for f in sorted(W.glob("server*.log")):
    t = [l[:900] for l in f.read_text("utf-8", "replace").splitlines() if pw not in l and "assword" not in l]; (ART / f.name).write_text("\n".join(l for l in t if KEEP.search(l) and "generate-progress" not in l and "load-progress" not in l)[-900000:] + "\n--- tail ---\n" + "\n".join(t[-80:]), encoding = "utf-8")
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
