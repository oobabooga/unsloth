#!/usr/bin/env python3
"""Image models on a Ryzen AI PC with 32 GB of RAM, over Studio's HTTP routes. An arm is VIEW + MODEL. Views: M main and P patch on the small PC (the GPU's pool reads 15,974 MiB, a
ballast leaves 28,448 MiB of RAM, really), N patch without its RAM limit for a picture, F patch on the machine as it is, G main as it is. Models: Q Qwen-Image-2.1 GGUF, A the same on Auto, Z Z-Image-Turbo on Auto, K FLUX.2 klein 4B on Auto, T Z-Image-Turbo GGUF, W klein 4B GGUF."""
import psutil, argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r22i"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "PQ,MQ,FQ")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R22I_LIMIT_MIN", "150")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R22I_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r22i"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r22i-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = json.loads(os.environ.get("R22I_CFG") or "{}"); POOL, RAM, FREE = 11878, 23756, 19700  # a 24 GB PC
MODELS = {"c": (dict(model_path = "unsloth/FLUX.1-Kontext-dev-GGUF", gguf_filename = "flux1-kontext-dev-Q4_K_M.gguf"), 12), "l": (dict(model_path = "unsloth/Qwen-Image-Layered-GGUF", gguf_filename = "qwen-image-layered-Q3_K_M.gguf"), 10), "Q": (dict(model_path = "unsloth/Qwen-Image-2.1-GGUF", gguf_filename = "qwen-image-2.1-Q4_K_M.gguf"), 10), "A": (dict(model_path = "Qwen/Qwen-Image-2.1"), 10), "Z": (dict(model_path = "Tongyi-MAI/Z-Image-Turbo"), 9),
          "K": (dict(model_path = "black-forest-labs/FLUX.2-klein-4B"), 4), "T": (dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q4_K_M.gguf"), 9), "W": (dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf"), 4), "3": (dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf"), 16)}
if CFG: MODELS = {k: (CFG["model"], 2) for k in MODELS}
ASK = ["A small brown teddy bear with a red scarf on a wooden table, studio photo.", "A cozy living room with a green sofa and a tall window, evening light, photo.", "A red vintage bicycle leaning on a brick wall, morning sun, photo.", "A lighthouse on a rocky coast at dusk, waves, wide photo.", "A bowl of oranges on a blue tablecloth, window light, photo.", "A narrow street in an old town after rain, lanterns, photo."]
KEEP = re.compile(r"sd_cpp|sd\.cpp|sd-server|too large for PyTorch|auto-fit|native engine|get_learned|sampling completed|decode_first|loading tensors|segments|diffusion\.(vae|loaded|transformer_quant|load_failed|memory|speed|offload|plan|denoiser)|r22i meter|out of memory|OutOfMemory|Traceback|stream|resident|text_encoder_quant", re.I); seen = {}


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
    d = c.images_file(c.images_generate(prompt, timeout = 3000, **f)["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); out.with_name(f"{Path(x['meter_file']).stem[6:]}_{name}.png").write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def body(c, x, w):
    m, steps = MODELS[x["arm"][1]]; kw = {}
    if x["arm"][0] in "FG" and "P" + x["arm"][1] in seen: kw = {k: v for k, v in seen["P" + x["arm"][1]].items() if v}  # the files the small PC picked
    x["asked"] = kw
    step(x, w, "plan", lambda: {k: str(v)[:400] for k, v in c.images_download_plan(m["model_path"], **{k: v for k, v in m.items() if k != "model_path"}, **kw).items() if k in ("incompatible_reason", "incompatible_code", "required_bytes", "total_bytes")})
    step(x, w, "load", lambda: load(c, m, **kw)); l = x["steps"]["load"]
    if l.get("error"): return
    if x["arm"][0] == "P": seen[x["arm"]] = {"transformer_quant": l.get("transformer_quant") or "none", "text_encoder_quant": l.get("text_encoder_quant")}
    if x["arm"][1] in "cl":  # edits a drawing of ours
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (1024, 1024), "#cfe3ee"); q = ImageDraw.Draw(im); q.rectangle((0, 640, 1024, 1024), fill = "#8b5a2b"); q.ellipse((330, 330, 690, 690), fill = "#c0392b"); q.rectangle((470, 250, 550, 350), fill = "#2e7d32"); b = io.BytesIO(); im.save(b, "PNG"); src = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        kw = {"workflow": "edit"} if x["arm"][1] == "c" else {}
        for n, t in (("1", "Make the red ball blue, keep everything else."), ("2", "Turn it into a watercolor painting.")): step(x, w, n, lambda n = n, t = t: pic(c, x, n, t, steps, init_image = src, **kw))
        return
    for n, t, side in (("1", 0, 1024), ("2", 1, 1024), ("1_again", 0, 1024), ("s", 3, 768), ("w1", 2, 1536)): step(x, w, n, lambda n = n, t = t, side = side: pic(c, x, n, ASK[t], steps, width = CFG.get("side", side), height = CFG.get("side", side)))


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


TE = {"q4": "q4_k_m", "q8": "q8_0"}  # arm suffix: the engine's text encoder file, BF16 without one
def fetch():
    """Every large file before the first arm, so no arm downloads under the ballast."""
    ks = {x[1] for x in a.arms.split(",")}; want = [(MODELS[k][0]["model_path"], MODELS[k][0]["gguf_filename"]) for k in ks if "gguf_filename" in MODELS[k][0]]
    if ks & set("WT"): want.append(("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"))
    if "l" in ks: want.append(("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"))
    if "c" in ks: want += [("unsloth/FLUX.1-schnell", f) for f in ("text_encoder/model.safetensors", "text_encoder_2/*", "ae.safetensors")]
    if "3" in ks: want.append(("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"))
    want += [("unsloth/Qwen3-4B-GGUF", f"Qwen3-4B-{t.upper()}.gguf") for s, t in TE.items() if any(x.endswith(s) for x in a.arms.split(","))]
    for repo, f in want:
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); r.setdefault("fetch", []).append([repo, f, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()


def serve(arm, be):
    from studio_client import StudioClient
    small = arm[0] in "MPL"; x = {"arm": arm, "small": small, "steps": {}, "at_min": round((time.time() - T0) / 60, 1), "meter_file": str(out.with_name(f"meter_{arm}_{len(r['runs']) + 1}.jsonl"))}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; bal = hold = None; bs = tmp / f"ballast_{arm}.jsonl"
    try:
        if small and not CFG:
            m0 = {l.split(":")[0]: int(l.split()[1]) >> 10 for l in open("/proc/meminfo") if l.split()[1].isdigit()}
            if m0["MemTotal"] < 40000 or m0["MemTotal"] - m0["MemAvailable"] > 30000: raise RuntimeError(f"too small, or somebody else works here: {m0['MemTotal']} {m0['MemAvailable']}")
            hold = subprocess.Popen([sys.executable, str(H / "gtt_hold.py"), "--leave", str(POOL - 300)], stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True); x["gtt_hold"] = hold.stdout.readline().strip(); print(x["gtt_hold"], flush = True)
            if not x["gtt_hold"].startswith("READY"): raise RuntimeError("no GPU hold: " + x["gtt_hold"] + hold.stdout.read()[-600:])
            bal = subprocess.Popen([sys.executable, str(H / "ballast.py"), "--free", str(9000 if arm[0] == "L" else FREE), "--state", str(bs)], stdout = subprocess.PIPE, text = True, env = dict(os.environ, BALLAST_ANYWHERE = "1"))
            if bal.stdout.readline().strip() != "READY": raise RuntimeError("no ballast")
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R22I_PYDEPS")])]), R22I_METER = x["meter_file"], R22I_POOL = str(POOL if small else 0), R22I_RAM = str(RAM if small else 0), **({"UNSLOTH_DIFFUSION_ENGINE": "sd_cpp"} if arm[0] == "E" else {}), **({"UNSLOTH_SD_CPP_TEXT_ENCODER_QUANT": TE[arm[2:]]} if arm[2:] in TE else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        srv = subprocess.Popen([*(["taskset", "-c", "0-7,16-23"] if small else []), sys.executable, str(H / "measured_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); w = Watch(srv.pid)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(float(os.environ.get("R22I_SETTLE", "8"))); body(c, x, w)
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
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"P": head, "L": head, "E": head, "F": head, "M": base, "G": base}
        r["trees"] = {k: "def apu_memory_at_best" in (d / "core/inference/diffusion_memory.py").read_text(encoding = "utf-8") for k, d in (("head", head), ("base", base))}
        fetch()
        for arm in a.arms.split(","): serve(arm, trees[arm[0]])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
