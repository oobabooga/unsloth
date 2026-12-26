#!/usr/bin/env python3
"""Picture tools on an installation without PyTorch: the checkout's own installer, Studio's server, the routes the Images page uses. Head state only."""
import argparse, base64, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time, traceback, urllib.error, urllib.request
from pathlib import Path
H = Path(__file__).resolve().parent / "msk"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--plan", default = "small"); p.add_argument("--budget", type = float, default = 150)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); WIN = os.name == "nt"; R = {"state": a.state, "plan": a.plan, "steps": {}}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "msk"; home = W / "studio"; home.mkdir(parents = True, exist_ok = True); (W / "home").mkdir(exist_ok = True); ART = out.parent / "msk"; ART.mkdir(exist_ok = True)
ROOT = Path(os.path.abspath(a.checkout)); BE = ROOT / "studio" / "backend"; pw = "msk-" + secrets.token_hex(8); API = "/api/inference"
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
def data(name): return "data:image/png;base64," + base64.b64encode((ART / f"{name}.png").read_bytes()).decode()
def pic(op, src, dst, **k):
    x = subprocess.run([str(PY), "-I", str(H / "pic.py"), op, str(ART / f"{src}.png"), str(ART / f"{dst}.png"), json.dumps(k)], capture_output = True, text = True, timeout = 600); m = re.search(r"^PIC (.*)$", x.stdout, re.M)
    if not m: raise RuntimeError(x.stderr[-600:])
    return json.loads(m[1])
def make(name, **b):
    d = M["st"].get("generation_defaults") or {}; b = {"seed": 42, "enhance_prompt": False, **{k: d[k] for k in ("steps", "guidance") if d.get(k) is not None}, **b}
    t = time.time(); r = req("POST", f"{API}/images/generate", b, timeout = 2400)["images"][0]; s = round(time.time() - t, 1)
    (ART / f"{name}.png").write_bytes(req("GET", f"{API}/images/gallery/{r['id']}/file", raw = True, timeout = 300)); return {"make_s": s, "record": {k: v for k, v in r.items() if k in ("width", "height", "steps", "strength", "seed", "workflow", "guidance")}}
def fit(w, h):
    side = min(1024, max(512, (w * h) ** 0.5)); f = side / (w * h) ** 0.5; return {"width": round(w * f / 16) * 16, "height": round(h * f / 16) * 16}
KEEPIT = "Keep the rest of the picture exactly the same."
def erase(name, src, strokes, seed):
    p = pic("paint", src, f"{src}_{name}_painted", strokes = strokes); c = p["key"]
    ask = f"Fill the flat {c} areas with the background that would be there, continuing the surrounding scene naturally. Whatever was there is gone: do not draw it again, and add nothing new. Leave no {c}. {KEEPIT}"
    return {**p, "strokes": strokes, **make(f"{src}_{name}_s{seed}_raw", prompt = ask, workflow = "edit", init_image = data(f"{src}_{name}_painted"), seed = seed, **fit(p["w"], p["h"]))}
def inpaint(src, tag, prompt, strokes, strength, seed, **k):
    pic("mask", src, f"{src}_{tag}_mask", strokes = strokes); return make(f"{src}_{tag}_i{int(strength * 100)}_s{seed}", prompt = prompt, init_image = data(src), mask_image = data(f"{src}_{tag}_mask"), strength = strength, seed = seed, **k)
def ordered(src, tag, thing, strokes, seed):
    p = pic("paint", src, f"{src}_{tag}_painted", strokes = strokes, spread = 1.0); c = p["key"]
    return make(f"{src}_{tag}_edit_s{seed}", prompt = f"Draw {thing} in the flat {c} area, and fill what is left of the area with the surrounding scene. Leave no {c}. {KEEPIT}", workflow = "edit", init_image = data(f"{src}_{tag}_painted"), seed = seed, **fit(p["w"], p["h"]))
def extend(src, name, ratio, seed):
    p = pic("grow", src, f"{src}_{name}_canvas", ratio = ratio)
    return {**p, **make(f"{src}_{name}_s{seed}_raw", prompt = f"Fill the flat gray areas along the edges by continuing the scene naturally into them, with no visible seam, border or frame. Leave no gray areas. Keep the original part of the picture exactly the same.", workflow = "edit", init_image = data(f"{src}_{name}_canvas"), seed = seed, **fit(p["W"], p["H"]))}
SCENES = {
 "fox": ("a photo of a red fox sitting in the snow at sunset, warm plain sky, hills in the distance", 512, 512),
 "beach": ("a wide photo of an empty beach under a clear blue sky that fades to pale near the horizon, one white sailing boat far away", 1024, 1024),
 "park": ("a photo of a park with a large green lawn in the foreground, trees behind, soft daylight", 1024, 768),
 "harbour": ("a photo of old stone houses at a harbour at dusk, dark trees, plain blue evening sky, lit windows", 1024, 1024),
 "wall": ("a photo of a red bicycle leaning on an old brick wall, cobblestones in front", 1536, 1152),
 "tower": ("a photo of a lighthouse on a green cliff, clear evening sky", 800, 1200),
}
def line(w, *pts): return [{"width": w, "points": [list(p) for p in pts]}]
ERASE = {"fox": ("sky", line(0.16, (0.72, 0.1), (0.9, 0.12))), "beach": ("sky", line(0.14, (0.3, 0.2), (0.7, 0.24))), "harbour": ("roof", line(0.16, (0.35, 0.3), (0.6, 0.3))), "park": ("lawn", line(0.18, (0.3, 0.8), (0.6, 0.8))), "wall": ("wheel", line(0.2, (0.3, 0.6), (0.7, 0.6))), "tower": ("sky", line(0.16, (0.3, 0.12), (0.7, 0.2)))}
BALLOON = ("balloon", "a red hot air balloon in the sky", "a red hot air balloon"); BENCH = ("bench", "a wooden bench", "a wooden bench")
INPAINT = {"beach": (*BALLOON, line(0.26, (0.35, 0.22), (0.6, 0.22), (0.6, 0.3), (0.35, 0.3))), "park": (*BENCH, line(0.26, (0.35, 0.72), (0.65, 0.72))), "fox": (*BALLOON, line(0.2, (0.13, 0.15), (0.26, 0.15)))}
MODELS = {"klein3": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-UD-Q4_K_XL.gguf"), "zimage": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), "qwen21": ("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf"), "qwen": ("unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-Q4_K_M.gguf"), "klein2": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf")}
def run(k):
    k, _, how = k.partition("_"); n = lambda x: x if k == "klein3" else f"{k}_{x}"; body = {"model_path": MODELS[k][0], "gguf_filename": MODELS[k][1], "model_kind": "gguf"}
    step(n("plan"), lambda: {q: z for q, z in req("POST", f"{API}/images/download-plan", body, timeout = 300).items() if z not in (None, [], "")})
    v = step(n("load"), lambda: load(body))
    if not v or v.get("error"): return
    small = how == "small"; lean = {"steps": 20} if how == "lean" else {}; names = ["fox", "park"] if lean else ["fox"] if small else ["beach", "park", "fox"] if how == "inpaint" else list(SCENES); edits = any(w in ("edit", "reference") for w in M["st"].get("workflows") or [])
    for s in names:
        p, w, h = SCENES[s]; step(f"scene_{s}", lambda: make(s, prompt = p, width = 768 if lean and w > 768 else w, height = 576 if lean and h > 576 else h, **lean))
    if how not in ("inpaint", "lean") and edits:
        for s in names:
            for seed in (1,) if small else (1, 2): step(f"erase_{s}_{seed}", lambda: erase(ERASE[s][0], s, ERASE[s][1], seed))
    for s in [x for x in INPAINT if x in names]:
        tag, p, thing, st = INPAINT[s]
        for seed in (1,) if small else (1, 2):
            for g in (0.6, 1.0) if small else (0.6, 0.8, 0.9, 1.0): step(f"inpaint_{s}_{int(g * 100)}_{seed}", lambda: inpaint(s, tag, p, st, g, seed, **lean))
            if edits: step(f"order_{s}_{seed}", lambda: ordered(s, tag, thing, st, seed))
    if how not in ("inpaint", "lean") and edits:
        for s, r in [("fox", 16 / 9)] if small else [("tower", 1.0), ("fox", 16 / 9), ("beach", 16 / 9), ("harbour", 2 / 3), ("wall", 1.0)]: step(f"extend_{s}", lambda: extend(s, "grown", r, 1))
try:
    t = time.time(); L = out.parent / "msk_install.log"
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
KEEP = re.compile(r"image|sd_cpp|sd\.cpp|sd-server|sd-cli|native|Traceback|Error|ERROR|WARN|stable-diffusion", re.I)
for f in sorted(W.glob("server*.log")):
    t = [l[:900] for l in f.read_text("utf-8", "replace").splitlines() if pw not in l and "assword" not in l]; (ART / f.name).write_text("\n".join(l for l in t if KEEP.search(l) and "generate-progress" not in l and "load-progress" not in l)[-900000:] + "\n--- tail ---\n" + "\n".join(t[-80:]), encoding = "utf-8")
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
