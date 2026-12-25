"""MiniMax-H3 video INT8 with a LoRA: tree P (head) against its parent B (base) on one card, 864x480, 124 frames, one seed.
Servers in this order: P (load with the LoRA, clips a1 a2, LoRA out, clip off, LoRA in, clip back), B (load with the LoRA, clips a1 a2), P again (load without a LoRA, clip plain, load with it, clip a3; not with --int8 on).
If P and B differ: B once more, uncompiled (eager), one clip. TORCH_LOGS=graph_code gives the ops of every compiled block, so the log shows how often each block rounds its inputs to INT8."""
import argparse, gzip, json, os, re, secrets, signal, socket, statistics, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument("--state", default="head"); p.add_argument("--checkout"); p.add_argument("--python"); p.add_argument("--out"); p.add_argument("--int8", default="auto"); p.add_argument("--steps", type=int, default=8); p.add_argument("--limit-min", type=float, default=100)
a, _ = p.parse_known_args(); T0 = time.time(); HERE = Path(__file__).resolve().parent; STUB = os.environ.get("R25R_STUB")
if a.checkout:
    P = Path(a.checkout).resolve() / "studio" / "backend"; TREES = {"P": P, "B": P.parents[1].parent / "base" / "studio" / "backend"}; PY = a.python or sys.executable; OUT = Path(a.out).resolve().parent; RES = Path(a.out).resolve()
else: TREES = {"P": Path(os.environ["STUDIO_HEAD_BACKEND"]), "B": Path(os.environ["STUDIO_BACKEND"])}; PY = os.environ.get("STUDIO_HEAD_PYTHON") or os.environ["STUDIO_PYTHON"]; OUT = Path(os.environ.get("R25R_OUT") or HERE / "out"); RES = OUT / "results.json"
OUT.mkdir(parents=True, exist_ok=True); TMP = Path(os.environ.get("R25R_TMP") or os.environ.get("RUNNER_TEMP") or HERE) / "r25r_run"; TMP.mkdir(parents=True, exist_ok=True)
LORA = [{"id": "Jojocodex/minimax-h3-Camera-Motion-lora:camera_motion_h3_lora_v1_1000_pruned.safetensors", "weight": 1.0}]
PROMPT = "camera motion, an elderly potter shapes a clay bowl on a spinning wheel in a sunlit workshop, hands wet with clay"
KEEP = re.compile(r"h3_|video\.loaded|lora|out of memory|OutOfMemory|load_failed|recompil|int8|Traceback|Error", re.I); r = {"state": a.state, "int8": a.int8, "steps": a.steps, "servers": [], "clips": {}}
def save(): RES.write_text(json.dumps(r, indent=1))
def log(*x): print(time.strftime("%H:%M:%S"), f"+{time.time() - T0:.0f}s", *x, flush=True)
def smi():
    try: return int(float(subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout.split()[0]))
    except Exception: pass
    try: return max(int(f.read_text()) for g in ("mem_info_vram_used", "mem_info_gtt_used") for f in Path("/sys/class/drm").glob(f"card*/device/{g}")) >> 20
    except Exception: return 0
class Peak(threading.Thread):
    def __init__(s): super().__init__(daemon=True); s.go, s.top = True, 0; s.start()
    def run(s):
        while s.go: s.top = max(s.top, smi()); time.sleep(0.4)
    def end(s): s.go = False; s.join(20); return s.top
class Client:
    def __init__(s, port, pw): s.base, s.pw, s.tok = f"http://127.0.0.1:{port}", pw, None
    def j(s, m, path, b=None, timeout=900, raw=False):
        h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + s.tok} if s.tok else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(s.base + path, None if b is None else json.dumps(b).encode(), h, method=m), timeout=timeout) as q: d = q.read(); return d if raw else json.loads(d)
        except urllib.error.HTTPError as e: raise RuntimeError(f"{m} {path} {e.code}: {e.read()[:600].decode(errors='replace')}")
    def login(s):
        o = s.j("POST", "/api/auth/login", {"username": "unsloth", "password": s.pw}); s.tok = o["access_token"]
        if o.get("must_change_password"): new = s.pw + "X1"; s.j("POST", "/api/auth/change-password", {"current_password": s.pw, "new_password": new}); s.pw = new; s.login()
def census(text):   # ops of every compiled graph; equal graphs once, with their number
    seen = {}
    for g in text.split("TRACED GRAPH")[1:]:
        ops = {}
        for l in g.splitlines():
            if "__graph_code" not in l: continue
            for o in re.findall(r"= torch\.ops\.(unsloth\w*\.\w+)", l): ops[o] = ops.get(o, 0) + 1
        if ops: k = json.dumps(ops, sort_keys=True); seen[k] = seen.get(k, 0) + 1
    out = []
    for k, n in seen.items():
        o = json.loads(k); out.append({"graphs": n, "quant": sum(v for x, v in o.items() if re.search(r"act_quant|rotq", x)), "gemm": sum(v for x, v in o.items() if re.search(r"mm_dequant|w8a8_mm", x)), "ops": o})
    return out
LIVE = []
def stop(q):
    for sig, w in ((signal.SIGTERM, 60), (signal.SIGKILL, 20)):
        try: os.killpg(q.pid, sig); q.wait(w); break
        except Exception: continue
    if q in LIVE: LIVE.remove(q)
def serve(name, side, body):
    tree = TREES[side]; x = {"name": name, "side": side, "loads": []}; r["servers"].append(x); pw = "r25r-" + secrets.token_urlsafe(10); home = TMP / f"home_{side}"; home.mkdir(exist_ok=True); lp = TMP / f"{name}.log"
    pwf = home / "r25r_pw"; first = not pwf.exists(); pw = pw if first else pwf.read_text()
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONDONTWRITEBYTECODE") and not k.startswith(("UNSLOTH_", "HF_HUB_OFFLINE")) and (not a.checkout or ("TOKEN" not in k and "API_KEY" not in k))}
    env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", UNSLOTH_STUDIO_HOME=str(home), UNSLOTH_DISABLE_AUTO_UPDATES="1", HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONPATH=str(tree), TORCH_LOGS="graph_code", **({"UNSLOTH_STUDIO_PASSWORD": pw} if first else {}))
    if a.checkout: env["HF_HOME"] = os.environ.get("R25R_HF") or str(TMP / "hf"); env.pop("HF_HUB_CACHE", None); env.pop("HUGGINGFACE_HUB_CACHE", None)
    q = None; t = time.time()
    try:
        q = subprocess.Popen([PY, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd=tree, env=env, stdout=open(lp, "w"), stderr=subprocess.STDOUT, start_new_session=True); LIVE.append(q); c = Client(port, pw)
        while True:
            if q.poll() is not None or time.time() - t > 900: raise RuntimeError("server did not start")
            try: c.j("GET", "/api/health", timeout=10); break
            except Exception: time.sleep(1)
        c.login(); pwf.write_text(c.pw); body(c, x, q)
    except Exception as e: x["error"] = f"{type(e).__name__}: {e}"[:1500]
    finally:
        if q: stop(q)
        L = [l for l in lp.read_text(errors="replace").splitlines() if "assword" not in l and pw not in l] if lp.exists() else []
        x["census"] = census("\n".join(L)); x["events"] = [l[:700] for l in L if "__graph_code" not in l and KEEP.search(l)][:200]; gzip.open(OUT / f"{name}.log.gz", "wt").write("\n".join(L)); lp.unlink(missing_ok=True)
        log("SERVER", name, "graphs", json.dumps([{k: g[k] for k in ("graphs", "quant", "gemm")} for g in x["census"]])[:900]); save(); time.sleep(3)
    if x.get("error"): log("ERROR", name, x["error"]); log("tail", *[l[:300] for l in L if "__graph_code" not in l][-25:], sep="\n"); raise RuntimeError(f"{name}: {x['error']}"[:900])
def load(c, x, q, loras, **kw):
    t = time.time(); kw = {**({"int8_attention": a.int8} if a.int8 != "auto" else {}), **kw}
    c.j("POST", "/api/inference/video/load", {"model_path": "MiniMaxAI/MiniMax-H3", **({"loras": loras} if loras else {}), **kw})
    while True:
        if q.poll() is not None: raise RuntimeError("server died during the load")
        g = c.j("GET", "/api/inference/video/load-progress")
        if g.get("phase") == "error" or g.get("error"): raise RuntimeError(f"load: {g.get('error')}"[:900])
        if g.get("phase") in ("ready", "completed") or (g.get("phase") is None and c.j("GET", "/api/inference/video/status").get("loaded")): break
        if time.time() - t > 3600: raise RuntimeError("load timeout")
        time.sleep(0.2)
    st = c.j("GET", "/api/inference/video/status"); x["loads"].append({"s": round(time.time() - t, 1), "lora": bool(loras), "kw": kw, **{k: st.get(k) for k in ("transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "speed_mode", "speed_optims", "attention_backend", "baked_lora_specs", "switchable_loras")}}); log("LOAD", x["name"], json.dumps(x["loads"][-1])[:900]); save()
DEC = "import av,hashlib,sys\nh=hashlib.sha256();n=0\nfor x in av.open(sys.argv[1]).decode(video=0): h.update(x.to_ndarray(format='rgb24').tobytes()); n+=1\nprint(n,h.hexdigest()[:16])"
DIST = "import av,sys,json,numpy as np\nA,B=([x.to_ndarray(format='rgb24').astype(np.int16) for x in av.open(f).decode(video=0)] for f in sys.argv[1:3])\nassert len(A)==len(B)\nd=[np.abs(x-y) for x,y in zip(A,B)]\nm=float(np.mean([(x.astype(np.float64)**2).mean() for x in d]))\nprint(json.dumps({'mean_abs':round(float(np.mean([x.mean() for x in d])),4),'max_abs':int(max(x.max() for x in d)),'psnr_db':round(10*np.log10(255**2/m),2) if m else 'same'}))"
def dist(n1, n2):
    q = subprocess.run([PY, "-c", DIST, str(OUT / f"{n1}.mp4"), str(OUT / f"{n2}.mp4")], capture_output=True, text=True); return json.loads(q.stdout) if q.returncode == 0 else {"error": q.stderr[-300:]}
def clip(c, x, q, name):
    if (time.time() - T0) / 60 > a.limit_min: raise RuntimeError("time limit of the job")
    w, t, seen = Peak(), time.time(), {}; c.j("POST", "/api/inference/video/generate", {"prompt": PROMPT, "seed": 101, "num_frames": 124, "steps": a.steps, "width": 864, "height": 480})
    while True:
        g = c.j("GET", "/api/inference/video/generate-progress", timeout=60); now = time.time() - t
        if g.get("active") and g.get("step") and g.get("phase") in (None, "denoise"): seen.setdefault(g["step"], now)
        if g.get("phase") == "decode": seen.setdefault("decode", now)
        if not g.get("active") and (g.get("phase") in ("completed", "failed", "cancelled") or g.get("error")): break
        if q.poll() is not None: raise RuntimeError("server died")
        if now > 2400: raise RuntimeError("clip timeout")
        time.sleep(0.05)
    k = {"s": round(time.time() - t, 2), "peak_mib": w.end(), "at": {str(i): round(v, 2) for i, v in seen.items()}}
    if {2, "decode"} <= set(seen): k["later_step_s"] = round((seen["decode"] - seen[2]) / (a.steps - 2), 3)
    if g.get("phase") != "completed": raise RuntimeError(f"clip {g.get('phase')}: {g.get('error')}"[:900])
    f = OUT / f"{name}.mp4"; f.write_bytes(c.j("GET", f"/api/inference/video/gallery/{g['video']['id']}/file", raw=True, timeout=300)); h = subprocess.run([PY, "-c", DEC, str(f)], capture_output=True, text=True); k["frames"] = h.stdout.strip() or h.stderr[-300:]; r["clips"][name] = k; log("CLIP", name, json.dumps(k)); save()
def p1(c, x, q): load(c, x, q, LORA); clip(c, x, q, "P_a1"); clip(c, x, q, "P_a2"); load(c, x, q, None); clip(c, x, q, "P_off"); load(c, x, q, LORA); clip(c, x, q, "P_back")
def b1(c, x, q): load(c, x, q, LORA); clip(c, x, q, "B_a1"); clip(c, x, q, "B_a2")
def p2(c, x, q): load(c, x, q, None); clip(c, x, q, "P_plain"); load(c, x, q, LORA); clip(c, x, q, "P_a3")
def b2(c, x, q): load(c, x, q, LORA, speed_mode="eager"); clip(c, x, q, "B_eager")
def judge():
    K = r["clips"]; f = lambda n: K[n]["frames"]; S = {x["name"]: x for x in r["servers"]}; st = lambda ns: [K[n]["later_step_s"] for n in ns if n in K and "later_step_s" in K[n]]; ps, bs = st(["P_a2", "P_back", "P_a3"]), st(["B_a1", "B_a2"]); v = {}
    v["1 LoRA clip as the parent's"] = f("P_a2") == f("B_a2") and f("P_a1") == f("B_a1"); d = r["distance"] = {"P_a2 to B_a2": dist("P_a2", "B_a2"), "B_a1 to B_a2": dist("B_a1", "B_a2"), "P_a1 to P_a2": dist("P_a1", "P_a2"), "LoRA off to on": dist("P_off", "P_back")}
    if "B_eager" in K:
        d["B_eager to B_a2"] = dist("B_eager", "B_a2"); d["B_eager to P_a2"] = dist("B_eager", "P_a2"); m = lambda n: d[n].get("mean_abs", 1e9); v["1 LoRA clip as the parent's"] = m("P_a2 to B_a2") <= max(m("B_a1 to B_a2"), m("B_eager to B_a2") if d["B_eager to B_a2"].get("mean_abs") is not None else 0)
    v["2 LoRA in again = first LoRA clip"] = f("P_back") == f("P_a1"); v["3 LoRA visible"] = f("P_off") != f("P_back") and d["LoRA off to on"].get("mean_abs", 0) > 1
    r["step"] = {"P": ps, "B": bs, "pct": round(100 * (statistics.median(ps) / statistics.median(bs) - 1), 2) if ps and bs else None}; v["4 step at most +2%"] = r["step"]["pct"] is not None and r["step"]["pct"] <= 2
    pk = lambda ns: max(K[n]["peak_mib"] for n in ns if n in K); r["peak"] = {"P": pk(["P_a1", "P_a2", "P_back", "P_a3"]), "B": pk(["B_a1", "B_a2"])}; v["5 peak at most +0.2 GB"] = 0 < r["peak"]["P"] <= r["peak"]["B"] + 205
    big = lambda s: max((g for g in S[s]["census"] if g["gemm"] >= 5), key=lambda g: (g["quant"], g["graphs"]), default=None); gp, gb = big("P1"), big("B1"); r["engaged"] = {"P": gp, "B": gb}; v["6 shared quantisation engaged"] = bool(gp and gb and gp["gemm"] == gb["gemm"] and gp["quant"] == gb["quant"] - 2)
    if "P_plain" in K: v["extra: LoRA out = never loaded"] = f("P_off") == f("P_plain")
    r["verdict"] = v; r["PASS"] = all(v.values()); save(); log("STEP", json.dumps(r["step"]), "PEAK", json.dumps(r["peak"])); log("DISTANCE", json.dumps(d)); log("ENGAGED", json.dumps(r["engaged"])); log("VERDICT", "PASS" if r["PASS"] else "FAIL: " + "; ".join(k for k, y in v.items() if not y), json.dumps(v))
def _die(n, _f): sys.exit(128 + n)
for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP): signal.signal(s, _die)
rc = 1
try:
    if a.state == "head":
        r["trees"] = {k: "resolve_peft_forward()" in (d / "core/inference/video_lora.py").read_text() for k, d in TREES.items()}; assert r["trees"] == {"P": True, "B": False}, r["trees"]
        g = subprocess.run([PY, "-c", "import importlib.metadata as m, json\ndef v(n):\n try: return m.version(n)\n except Exception: return None\nprint(json.dumps({n: v(n) for n in ('peft','diffusers','transformers','torchao','torch','triton')}))"], capture_output=True, text=True); r["env"] = json.loads(g.stdout); r["card"] = subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || rocminfo | grep -m1 -o 'gfx[0-9]*'", shell=True, capture_output=True, text=True).stdout.strip(); log("ENV", r["env"], r["card"]); save()
        serve("P1", "P", p1); serve("B1", "B", b1)
        if a.int8 == "auto": serve("P2", "P", p2)
        if any(r["clips"][x]["frames"] != r["clips"][y]["frames"] for x, y in (("P_a1", "B_a1"), ("P_a2", "B_a2"))): log("NOTE P and B differ: one uncompiled clip of B"); serve("B2", "B", b2)
        judge(); rc = 0 if r["PASS"] else 2
    else: rc = 0
except BaseException as e: r["error"] = f"{type(e).__name__}: {e}"[:1500]; log("STOPPED", r["error"])
finally:
    for q in list(LIVE): stop(q)
r["min"] = round((time.time() - T0) / 60, 1); save(); log("R25R_DONE rc", rc, r["min"], "min"); sys.exit(0 if a.checkout else rc)
