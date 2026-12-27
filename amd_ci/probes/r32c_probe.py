#!/usr/bin/env python3
"""The same GGUF file through two engines of Studio, same seed, over its HTTP routes. An arm: V native engine or T PyTorch, a model letter, switches, =names of the pictures (all when left out)."""
import psutil, argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r32c"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "V,T")
p.add_argument("--rev", default = ""); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R32C_LIMIT_MIN", "150")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R32C_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r32c"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r32c-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = json.loads(os.environ.get("R32C_CFG") or "{}"); POOL, RAM, FREE = 11878, 23756, 19700  # a 24 GB PC
GGUF = dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q8_0.gguf")
W, HI = 1248, 832  # the size to which the engine shrinks a 3000x2000 reference picture
ASK = {"dog": ["Change the red bricks at the bottom of the picture to blue bricks. Keep everything else unchanged.", "Put a yellow tennis ball on the ground in front of the dog. Keep everything else unchanged."],
       "sweater": ["Change the background to plain dark green fabric. Keep the knitted sweater unchanged.", "Put a pair of small silver scissors to the left of the knitted sweater. Keep everything else unchanged."],
       "page": ["Put a red apple on the marble table to the left of the book. Keep the book and its text unchanged.", "Change the marble table to a dark wooden table. Keep the book and its text unchanged."]}
QWEN = dict(model_path = "unsloth/Qwen-Image-Edit-2511-GGUF", gguf_filename = "qwen-image-edit-2511-Q4_K_M.gguf")
ASKQ = {"dog": "Put a red ball on the ground to the left of the dog. Keep everything else unchanged.", "sweater": "Change the dark blue collar on the right side of the knitted sweater to bright red. Keep everything else unchanged.",
        "page": "Put a green apple on the marble table to the left of the book. Keep the book and its text unchanged."}
# Engines built here: 0 = the engine of today, 1 = with the resize, 2 = with the resize and the picture positions. An arm: V released engine, 0 / 1 / 2 ours, T PyTorch; then q = Qwen-Image-Edit, else FLUX.3 klein
SDK = "1.4.328.1"; SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"; ENG = tmp / "eng"
def sh(c, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = ENG, env = {**env, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 2400)
    if q.returncode: r["build_log"] = q.stdout[-6000:]; save(); raise RuntimeError(f"rc {q.returncode}: {c[:160]} {q.stdout[-1500:]}")
def build(rev):
    t = time.time(); ENG.mkdir(parents = True); S = ENG / "sdk/x86_64"
    sh(f"curl -fsSL --retry 5 --retry-all-errors -o s.tar.xz https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz & git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q {rev}; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; cd ..; wait; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; python3 -m venv b; b/bin/pip install -q ninja cmake")
    e = dict(PATH = f"{ENG}/b/bin:{S}/bin:" + env["PATH"], VULKAN_SDK = str(S))
    for n, patch in (("0", None), ("1", "resize"), ("2", "positions")):
        if patch: sh(f"cd f; git apply {H}/{patch}.patch")
        sh(f"cd f; [ -d build ] || cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DSD_VULKAN=ON; cmake --build build --target sd-server sd-cli; mkdir -p ../e{n}; cp build/bin/sd-server build/bin/sd-cli ../e{n}/", **e)
        r.setdefault("engines", {})[n] = [round(time.time() - t), hashlib.sha256((ENG / f"e{n}/sd-server").read_bytes()).hexdigest()[:12]]; print("built", r["engines"], flush = True); save()
KEEP = re.compile(r"r32c|[Ss]cheduler|sampl(er|ing)|sigma|cache|compile|sd_cpp|sd\.cpp|sd-server|too large for PyTorch|auto-fit|native engine|get_learned|sampling completed|decode_first|loading tensors|segments|diffusion\.(vae|loaded|transformer_quant|load_failed|memory|speed|offload|plan|denoiser)|r32c meter|reference|philox|noise|out of memory|OutOfMemory|Traceback|stream|resident|text_encoder_quant", re.I); seen = {}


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


def pic(c, x, name, prompt, photo, seed):
    from PIL import Image
    kw = {}
    if photo:
        if photo[1] == "full": raw, kind = (H / f"{photo[0]}.jpg").read_bytes(), "jpeg"
        else:
            b = io.BytesIO(); Image.open(H / f"{photo[0]}.jpg").convert("RGB").resize((W, HI), Image.LANCZOS).save(b, "PNG"); raw, kind = b.getvalue(), "png"
        kw = dict(init_image = f"data:image/{kind};base64," + base64.b64encode(raw).decode(), workflow = "edit")
    g = c.images_generate(prompt, timeout = 3000, width = W, height = HI, steps = 16, seed = seed, **kw)["images"]; d = c.images_file(g[0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB")
    out.with_name(f"{x['arm']}_{name}.png").write_bytes(d); return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def qpic(c, x, name, prompt, photo):
    from PIL import Image, ImageOps
    b = io.BytesIO(); ImageOps.fit(Image.open(H / f"{photo}.jpg").convert("RGB"), (640, 480), Image.LANCZOS).save(b, "PNG")
    g = c.images_generate(prompt, timeout = 3000, width = 640, height = 480, steps = 40, guidance = 4, seed = 42, init_image = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), workflow = "edit")["images"]; d = c.images_file(g[0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB")
    out.with_name(f"{x['arm']}_{name}.png").write_bytes(d); return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


def body(c, x, w):
    q = "q" in x["arm"]; model = QWEN if q else GGUF
    kw = {"text_encoder_quant": "none"} if x["arm"][0] == "T" and not q else {}
    for i in range(3):  # the hub limits the runner's address
        n = "load" + (str(i) if i else ""); step(x, w, n, lambda: load(c, model, **kw))
        if not x["steps"][n].get("error"): break
        time.sleep(60)
    else: return
    if q:
        for photo, ask in ASKQ.items(): step(x, w, f"{photo}_q", lambda: qpic(c, x, f"{photo}_q", ask, photo))
        return
    if x["arm"][0] in "012":  # the photo as it is must give the same picture as the photo shrunk before
        for size in ("full", "small", "full2"): step(x, w, f"page1_{size}", lambda: pic(c, x, f"page1_{size}", ASK["page"][0], ("page", size.rstrip("2")), 42))
        return
    step(x, w, "warm", lambda: pic(c, x, "warm", "A red vintage bicycle leaning on a brick wall, morning sun, photo.", None, 42))
    step(x, w, "text", lambda: pic(c, x, "text", "A red vintage bicycle leaning on a brick wall, morning sun, photo.", None, 42))
    for seed in (42, 7):  # 42 decides; 7 shows how far one seed moves
        for photo, asks in ASK.items():
            for i, ask in enumerate(asks, 1):
                for size in ("full", "small"): step(x, w, f"{photo}{i}_{size}_{seed}", lambda: pic(c, x, f"{photo}{i}_{size}_{seed}", ask, (photo, size), seed))


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def fetch():
    want = [("unsloth/flux-3-image-klein-GGUF", GGUF["gguf_filename"]), ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"), ("unsloth/flux-3-image-klein-FP8", "vae/*"), ("unsloth/flux-3-image-klein", "text_encoder/*")]
    arms = a.arms.split(",")
    if not any("q" not in x for x in arms): want = []
    elif not any(x[0] == "T" and "q" not in x for x in arms): want = want[:3]
    if any("q" in x for x in arms): want += [(QWEN["model_path"], QWEN["gguf_filename"]), ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf"), ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-F16.gguf")]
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
        e = dict(env, PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R32C_PYDEPS")])]), R32C_METER = x["meter_file"], R32C_POOL = str(POOL if small else 0), R32C_RAM = str(RAM if small else 0), UNSLOTH_DIFFUSION_ENGINE = "diffusers" if arm[0] == "T" else "sd_cpp", **({"SD_SERVER_PATH": str(ENG / f"e{arm[0]}/sd-server"), "SD_CLI_PATH": str(ENG / f"e{arm[0]}/sd-cli")} if arm[0] in "012" else {}), R32C_SWITCH = arm.split("=")[0][2:], **({"UNSLOTH_SD_CPP_CONV_DIRECT": "0"} if "n" in arm.split("=")[0][2:] else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        srv = subprocess.Popen([*(["taskset", "-c", "0-7,16-23"] if small else []), sys.executable, str(H / "measured_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); w = Watch(srv.pid)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 7000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(float(os.environ.get("R32C_SETTLE", "8"))); body(c, x, w)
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
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        r["trees"] = str(head)
        if a.rev: build(a.rev)
        fetch()
        for arm in a.arms.split(","): serve(arm, base if arm[0] == "B" else head)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
