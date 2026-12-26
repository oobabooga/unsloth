#!/usr/bin/env python3
"""The same GGUF file through two engines of Studio, same seed, over its HTTP routes. An arm: V native engine or T PyTorch, a model letter, switches, =names of the pictures (all when left out)."""
import psutil, argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r31j"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "PQ,MQ,FQ")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R31J_LIMIT_MIN", "150")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R31J_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r31j"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r31j-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = json.loads(os.environ.get("R31J_CFG") or "{}"); POOL, RAM, FREE = 11878, 23756, 19700  # a 24 GB PC
MODELS = {"d": (dict(model_path = "unsloth/FLUX.1-dev-GGUF", gguf_filename = "flux1-dev-Q4_K_M.gguf"), 20, 3.5), "v": (dict(model_path = "unsloth/FLUX.2-dev-GGUF", gguf_filename = "flux2-dev-Q3_K_M.gguf"), 20, 4),
          "y": (dict(model_path = "unsloth/Qwen-Image-Edit-2511-GGUF", gguf_filename = "qwen-image-edit-2511-Q3_K_M.gguf"), 40, 4), "q": (dict(model_path = "unsloth/Qwen-Image-2512-GGUF", gguf_filename = "qwen-image-2512-Q3_K_M.gguf"), 50, 4),
          "c": (dict(model_path = "unsloth/FLUX.1-Kontext-dev-GGUF", gguf_filename = "flux1-kontext-dev-Q4_K_S.gguf"), 20, 2.5), "l": (dict(model_path = "unsloth/Qwen-Image-Layered-GGUF", gguf_filename = "qwen-image-layered-Q3_K_M.gguf"), 20, 2.5)}
# (name, prompt, side, steps or None = the model's own, guidance: None = not sent, 0 = the model's own)
PICS = {"d": (("short1536", 2, 1536, 12, None), ("own1536", 2, 1536, None, 0), ("own1024", 0, 1024, None, 0), ("own2048", 2, 2048, None, 0), ("own768", 3, 768, None, 0), ("hires", 0, 1024, None, 0), *((f"p{q}_{e}", q, 1536, None, 0, e) for q in (2, 1, 4) for e in (42, 1, 2, 3)), *((f"r{q}_{e}", q, 2048, None, 0, e) for q in (2, 1, 4) for e in (42, 1, 2, 3))), "v": (("short768", 3, 768, 6, None), ("own768", 3, 768, None, 0), ("short_bike", 2, 1024, 6, None), ("own_bike", 2, 1024, None, 0)),
        "q": (("short", 1, 1024, 10, None), ("own", 1, 1024, None, 0)), "y": (("water_short", 7, 1024, 10, None), ("water_short_cfg", 7, 1024, 10, 0), ("water_own", 7, 1024, None, 0)), "c": (("water_short", 7, 1024, 12, None), ("water_own", 7, 1024, None, 0)), "l": (("own", 7, 640, None, 0),)}
if CFG: MODELS = {k: (CFG["model"], 2) for k in MODELS}
ASK = ["A small brown teddy bear with a red scarf on a wooden table, studio photo.", "A cozy living room with a green sofa and a tall window, evening light, photo.", "A red vintage bicycle leaning on a brick wall, morning sun, photo.", "A lighthouse on a rocky coast at dusk, waves, wide photo.", "A bowl of oranges on a blue tablecloth, window light, photo.", "A narrow street in an old town after rain, lanterns, photo.", "Make the red ball blue, keep everything else.", "Turn it into a watercolor painting."]
KEEP = re.compile(r"r31j|[Ss]cheduler|sampl(er|ing)|sigma|cache|compile|sd_cpp|sd\.cpp|sd-server|too large for PyTorch|auto-fit|native engine|get_learned|sampling completed|decode_first|loading tensors|segments|diffusion\.(vae|loaded|transformer_quant|load_failed|memory|speed|offload|plan|denoiser)|r31j meter|out of memory|OutOfMemory|Traceback|stream|resident|text_encoder_quant", re.I); seen = {}


class Watch(threading.Thread):
    """Lowest free RAM, swap traffic, the GPU pool's use and the server's memory of every step."""
    def __init__(self, pid):
        super().__init__(daemon = True); self.pid, self.on = pid, True; self.gtt = next(iter(Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used")), None); self.reset(); self.start()
    def reset(self): self.v = {}
    def read(self):
        eng = [k for k in psutil.Process(self.pid).children(recursive = True) if k.name().startswith("sd-")]; self.v["engine_argv"] = " ".join(Path(c).name if "/" in c else c for c in eng[0].cmdline())[:900] if eng else self.v.get("engine_argv")
        for k in eng:
            for l in open(f"/proc/{k.pid}/status"):
                if l.startswith(("RssAnon", "RssFile", "VmSwap")): n = "engine_" + l.split(":")[0]; self.v[n] = max(self.v.get(n, 0), int(l.split()[1]) >> 10)
        d = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.split()[1].isdigit()}
        s = {l.split()[0]: int(l.split()[1]) for l in open("/proc/vmstat") if l.startswith(("pswpin", "pswpout", "oom_kill"))}; q = {}
        for l in open(f"/proc/{self.pid}/status"):
            if l.startswith(("RssAnon", "VmSwap", "RssFile", "RssShmem")): q[l.split(":")[0]] = int(l.split()[1]) >> 10
        return d, s, q, int(self.gtt.read_text()) >> 20 if self.gtt else 0
    def run(self):
        while self.on:
            try:
                d, s, q, g = self.read(); v = self.v
                v["min_available"] = min(v.get("min_available", 1 << 30), d["MemAvailable"]); v["min_free"] = min(v.get("min_free", 1 << 30), d["MemFree"]); v["max_gtt"] = max(v.get("max_gtt", 0), g); v["max_anon"] = max(v.get("max_anon", 0), q.get("RssAnon", 0)); v["max_anon_plus_gtt"] = max(v.get("max_anon_plus_gtt", 0), q.get("RssAnon", 0) + g); v["max_vmswap"] = max(v.get("max_vmswap", 0), q.get("VmSwap", 0))
                v.setdefault("first", s); v["swapped_out_pages"], v["swapped_in_pages"], v["oom_kills"] = (s.get(k, 0) - v["first"].get(k, 0) for k in ("pswpout", "pswpin", "oom_kill"))
            except Exception as e: self.v["watch_error"] = repr(e)[:150]
            time.sleep(0.1)
    def take(self): v = dict(self.v); v.pop("first", None); return v


def meter(x): f = Path(x["meter_file"]); return [json.loads(l) for l in f.read_text(encoding = "utf-8").splitlines()] if f.exists() else []
def step(x, w, name, call):
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return
    t = time.time(); v = x["steps"][name] = {}; n = len(meter(x)); w.reset()
    try: v.update(call() or {})
    except Exception as e: v["error"] = str(getattr(e, "detail", e))[:900]
    v["s"] = round(time.time() - t, 1); v["mem"] = w.take(); rows = meter(x)[n:]
    if rows: v["meter"] = rows
    print(x["arm"], name, json.dumps(v)[:1200], flush = True); save()


def load(c, m, **kw):
    c.images_load(**m, timeout = 5400, poll = 0.5, **kw); s = c.images_status()
    return {k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "cpu_offload", "memory_mode", "speed_mode", "attention_backend", "generation_defaults")}


def pic(c, x, name, prompt, steps, **kw):
    from PIL import Image
    f = dict(width = CFG.get("side", 1024), height = CFG.get("side", 1024), steps = steps, seed = 42); f.update(kw)
    g = c.images_generate(prompt, timeout = 7000, **f)["images"]; [out.with_name(f"{Path(x['meter_file']).stem[6:]}_{name}_layer{i}.png").write_bytes(c.images_file(h["id"])) for i, h in enumerate(g[1:], 1)]; d = c.images_file(g[0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); out.with_name(f"{Path(x['meter_file']).stem[6:]}_{name}.png").write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def body(c, x, w):
    k = x["arm"][1]; m, own, g = MODELS[k]; step(x, w, "load", lambda: load(c, m))
    for i in range(3):  # the hub limits the runner's address
        if not x["steps"]["load"].get("error"): break
        time.sleep(90); step(x, w, "load", lambda: load(c, m))
    if x["steps"]["load"].get("error"): return
    kw = {}
    if k in "cyl":  # edits a drawing of ours
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (1024, 1024), "#cfe3ee"); q = ImageDraw.Draw(im); q.rectangle((0, 640, 1024, 1024), fill = "#8b5a2b"); q.ellipse((330, 330, 690, 690), fill = "#c0392b"); q.rectangle((470, 250, 550, 350), fill = "#2e7d32"); b = io.BytesIO(); im.save(b, "PNG")
        kw = dict(init_image = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), **({} if k == "l" else {"workflow": "edit"}))
    want = x["arm"].split("=")[1].split("+") if "=" in x["arm"] else None
    for n, t, side, steps, gd, *sd in PICS[k]:
        if want and n not in want: continue
        step(x, w, n, lambda: pic(c, x, n, ASK[t], steps or own, width = side, height = side, seed = (sd or [42])[0], **kw, **({"hires": {"scale": 1.5, "denoise": 0.5}} if n == "hires" else {}), **({} if gd is None else {"guidance": g})))


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


TE = {"q4": "q4_k_m", "q8": "q8_0"}  # arm suffix: the engine's text encoder file, BF16 without one
def fetch():
    """Every large file before the first arm, so no arm downloads under the ballast."""
    ks = {x[1] for x in a.arms.split(",")}; want = [(MODELS[k][0]["model_path"], MODELS[k][0]["gguf_filename"]) for k in ks if "gguf_filename" in MODELS[k][0]]
    if any(x[0] != "T" for x in a.arms.split(",")):
        if ks & set("dc"): want += [("unsloth/FLUX.1-schnell", f) for f in ("text_encoder/model.safetensors", "text_encoder_2/*", "ae.safetensors")]
        if ks & set("qyl"): want.append(("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"))
        if "y" in ks: want.append(("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-F16.gguf"))
        if "v" in ks: want.append(("unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF", "Mistral-Small-3.2-24B-Instruct-2506-Q8_0.gguf"))
    for repo, f in want:
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); r.setdefault("fetch", []).append([repo, f, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()


def serve(arm, be):
    from studio_client import StudioClient
    small = False; x = {"arm": arm, "small": small, "steps": {}, "at_min": round((time.time() - T0) / 60, 1), "meter_file": str(out.with_name(f"meter_{arm.split('=')[0]}_{len(r['runs']) + 1}.jsonl"))}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; bal = hold = None; bs = tmp / f"ballast_{arm}.jsonl"
    try:
        if small and not CFG:
            m0 = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.split()[1].isdigit()}
            if m0["MemTotal"] < 40000 or m0["MemTotal"] - m0["MemAvailable"] > 30000: raise RuntimeError(f"too small, or somebody else works here: {m0['MemTotal']} {m0['MemAvailable']}")
            hold = subprocess.Popen([sys.executable, str(H / "gtt_hold.py"), "--leave", str(POOL - 300)], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True); x["gtt_hold"] = hold.stdout.readline().strip(); print(x["gtt_hold"], flush = True)
            if not x["gtt_hold"].startswith("READY"): raise RuntimeError("no GPU hold: " + x["gtt_hold"] + hold.stdout.read()[-600:])
            bal = subprocess.Popen([sys.executable, str(H / "ballast.py"), "--free", str(9000 if arm[0] == "L" else FREE), "--state", str(bs)], stdout = subprocess.PIPE, text = True, env = dict(os.environ, BALLAST_ANYWHERE = "1"))
            if bal.stdout.readline().strip() != "READY": raise RuntimeError("no ballast")
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R31J_PYDEPS")])]), R31J_METER = x["meter_file"], R31J_POOL = str(POOL if small else 0), R31J_RAM = str(RAM if small else 0), UNSLOTH_DIFFUSION_ENGINE = "diffusers" if arm[0] == "T" else "sd_cpp", R31J_SWITCH = arm.split("=")[0][2:], **({SIGMAS_ENV: "0"} if arm[0] == "T" and "s" in arm.split("=")[0][2:] else {}), **({"UNSLOTH_SD_CPP_CONV_DIRECT": "0"} if "n" in arm.split("=")[0][2:] else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        srv = subprocess.Popen([*(["taskset", "-c", "0-7,16-23"] if small else []), sys.executable, str(H / "measured_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); w = Watch(srv.pid)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 7000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(float(os.environ.get("R31J_SETTLE", "8"))); body(c, x, w)
        finally: x["server_exit_before_stop"] = srv.poll(); w.on = False; time.sleep(1); stop(srv)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:700]
    finally:
        for q in (bal, hold):
            if q: x.setdefault("helpers_alive", []).append(q.poll() is None); q.kill(); q.wait()
        x["ballast"] = [json.loads(l) for l in bs.read_text().splitlines()] if bs.exists() else []
        L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l]
        x["events"] = [l[:700] for l in L if KEEP.search(l)][:260]
        x["log_tail"] = [l[:300] for l in L][-60:]
        save(); print(json.dumps({k: v for k, v in x.items() if k not in ("events", "steps")})[:2000], flush = True); time.sleep(4)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["gpu_total_mib"] = torch.cuda.get_device_properties(0).total_memory >> 20 if torch.cuda.is_available() else None
    r["meminfo"] = open("/proc/meminfo").read().splitlines()[:16]; r["cgroup"] = open("/proc/self/cgroup").read().strip()[-200:]; r["gtt_total_mib"] = [int(f.read_text()) >> 20 for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_total")]; r["vram_total_mib"] = [int(f.read_text()) >> 20 for f in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")]
    if a.state == "head" and torch.cuda.is_available():  # the first numbers of the start noise, to compare with the engine's generator
        z = torch.randn((1, 16, 192, 192), generator = torch.Generator("cuda").manual_seed(42), device = "cuda", dtype = torch.bfloat16).float().flatten(); r["noise_bf16"] = [z[i].item() for i in (0, 1, 2, 3, 1000, 100000, 589823)]
        z = torch.randn((1, 16, 192, 192), generator = torch.Generator("cuda").manual_seed(42), device = "cuda").flatten(); r["noise"] = [z[i].item() for i in (0, 1, 2, 3, 1000, 100000, 589823)]
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = str(head)
        SIGMAS_ENV = re.search(r'^\w+_SIGMAS_ENV = "(\w+)"', (head / "core/inference/diffusion_flow_shift.py").read_text(encoding = "utf-8"), re.M)[1]  # "0" keeps the shipped schedule
        fetch()
        for arm in a.arms.split(","): serve(arm, base if arm[0] == "B" else head)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
