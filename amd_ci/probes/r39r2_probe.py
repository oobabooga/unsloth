#!/usr/bin/env python3
"""Pictures of the native engine on a Windows PC full of cached files: before and with the change that frees memory first."""
import argparse, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r39r2"; sys.path.insert(0, str(H)); import winmem
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "MZ")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R22V_LIMIT_MIN", "170")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R22V_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r39r2"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r22v-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = json.loads(os.environ.get("R22V_CFG") or "{}"); PCS = {}
for gb in (16, 32, 48, 64):  # shared part: Microsoft's formula; the real limit of this PC is about 68,500 MiB for all programs
    ram = gb * 1024 - 820; sh = int(min(0.8 * ram, max(ram - 16384, ram / 2))); PCS[gb] = dict(RAM = ram, FREE = ram - (4064 if gb == 16 else 3500), COMMIT = ram + 1052, SHARED = sh, POOL = int(0.75 * sh) + 512, HOLD = round((68500 - 337 - 0.655 * sh) / 1024))
for gb, k, free in ((32, 33, 23800), (48, 49, 27500)): PCS[k] = dict(PCS[gb], FREE = free)  # the same PCs with other programs open: about the least a load still accepts
def pc(arm): return PCS[16]
MODELS = {"Q": (dict(model_path = "unsloth/Qwen-Image-2.1-GGUF", gguf_filename = "qwen-image-2.1-Q4_K_M.gguf"), 10), "A": (dict(model_path = "Qwen/Qwen-Image-2.1"), 10), "Z": (dict(model_path = "Tongyi-MAI/Z-Image-Turbo"), 9),
          "V": (dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q8_0.gguf"), 4), "K": (dict(model_path = "black-forest-labs/FLUX.2-klein-4B"), 4), "T": (dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q4_K_M.gguf"), 9), "N": (dict(model_path = "unsloth/Qwen-Image-2512-GGUF", gguf_filename = "qwen-image-2512-Q4_K_M.gguf"), 10), "X": (dict(model_path = "krea/Krea-2-Turbo"), 8), "W": (dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf"), 4), "3": (dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf"), 16)}
if CFG: MODELS = {k: (CFG["model"], 2) for k in MODELS}
ASK = ["A small brown teddy bear with a red scarf on a wooden table, studio photo.", "A cozy living room with a green sofa and a tall window, evening light, photo.", "A red vintage bicycle leaning on a brick wall, morning sun, photo.", "A lighthouse on a rocky coast at dusk, waves, wide photo.", "A bowl of oranges on a blue tablecloth, window light, photo.", "A narrow street in an old town after rain, lanterns, photo."]
KEEP = re.compile(r"sd_cpp|sd\.cpp|sd-server|too large for PyTorch|auto-fit|native engine|get_learned|sampling completed|decode_first|loading tensors|segments|diffusion\.(loaded|free_pages|transformer_quant|load_failed|memory|speed|offload|plan|denoiser|vae)|r22v meter|out of memory|OutOfMemory|launch failure|Traceback|stream|resident|text_encoder_quant", re.I); seen = {}; W = winmem.Counters(tmp / "typeperf.log")


class Watch(threading.Thread):
    """Lowest free RAM, highest commit, the server's memory of every step."""
    def __init__(self, pid): super().__init__(daemon = True); self.pid, self.on = pid, True; self.reset(); self.start()
    def reset(self): self.v = {}
    def run(self):
        import psutil
        q = psutil.Process(self.pid)
        while self.on:
            try:
                m = winmem.mem(); v = self.v; v.setdefault("commit_first", m[2]); v.setdefault("limit_first", m[3]); v["min_available"] = min(v.get("min_available", 1 << 30), m[0]); v["commit_max"] = max(v.get("commit_max", 0), m[2]); v["limit_last"] = m[3]
                i = [x.memory_info() for x in (q, *q.children(recursive = True))]; e = [k for k in q.children(recursive = True) if k.name().startswith("sd-")]; v["engine_argv"] = " ".join(Path(c).name if ("/" in c or "\\" in c) else c for c in e[0].cmdline())[:900] if e else v.get("engine_argv"); v["engine_private"] = max(v.get("engine_private", 0), sum(getattr(k.memory_info(), "private", 0) for k in e) >> 20); v["max_rss"] = max(v.get("max_rss", 0), sum(x.rss for x in i) >> 20); v["max_private"] = max(v.get("max_private", 0), sum(getattr(x, "private", x.vms) for x in i) >> 20)
            except Exception as e: self.v["watch_error"] = repr(e)[:150]
            time.sleep(0.1)
    def take(self): return dict(self.v)


def meter(x): f = Path(x["meter_file"]); return [json.loads(l) for l in f.read_text(encoding = "utf-8").splitlines()] if f.exists() else []
def step(x, w, name, call):
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return
    t = time.time(); v = x["steps"][name] = {}; n = len(meter(x)); w.reset()
    try: v.update(call() or {})
    except Exception as e: v["error"] = str(getattr(e, "detail", e))[:1500]
    v["s"] = round(time.time() - t, 1); v["mem"] = w.take(); time.sleep(1.2 if winmem.WIN else 0); v["mem"].update(W.between(t, t + v["s"])); rows = meter(x)[n:]
    if rows: v["meter"] = rows
    print(x["arm"], name, json.dumps(v)[:1500], flush = True); save(); return not v.get("error")


def load(c, m, **kw):
    c.images_load(**m, timeout = 5400, poll = 0.5, **kw); s = c.images_status()
    return {k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "cpu_offload", "memory_mode", "speed_mode", "attention_backend", "generation_defaults")}


def pic(c, x, name, prompt, steps, **kw):
    from PIL import Image
    f = dict(width = CFG.get("side", 1024), height = CFG.get("side", 1024), steps = steps, seed = 42); f.update(kw)
    d = c.images_file(c.images_generate(prompt, timeout = 3000, **f)["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); out.with_name(f"{Path(x['meter_file']).stem[6:]}_{name}.png").write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


BIG_GB = 36; BIGS = [tmp / f"cached{i}.bin" for i in range(4)]; OTHERS = [tmp / f"hf/hub/models--other--big{i}/blobs/big.bin" for i in range(4)]
def memory(kind):
    """X: the memory is really free. Y: Windows holds a file in all of it. -> MiB really free after it"""
    sys.path.insert(0, str(Path(os.path.abspath(a.checkout)) / "studio" / "backend")); from core.inference import windows_free_pages as wfp
    for o, b in zip(OTHERS, BIGS):
        if o.exists(): os.replace(o, b)
    if not all(b.exists() for b in BIGS):
        import shutil
        block = os.urandom(1 << 24); gb = min(BIG_GB, int(shutil.disk_usage(tmp).free / 1e9) - 25); r["cached file GB"] = gb
        for b in BIGS:
            with open(b, "wb") as f: [f.write(block) for _ in range(gb * 16)]
    before = wfp.free_pages_mib()
    if kind == "H":
        for o, b in zip(OTHERS, BIGS): o.parent.mkdir(parents = True, exist_ok = True); os.replace(b, o)
    if kind != "X":
        for b in OTHERS if kind == "H" else BIGS:
            with open(b, "rb", buffering = 0) as f:
                while f.read(1 << 24): pass
        took = None
    else: took = [[wfp.drop_from_file_cache(str(b)) for b in BIGS], wfp._take_and_give_back(24000, lambda: False)]
    free, warm = wfp.free_pages_mib(), 0
    for p in Path(env.get("HF_HUB_CACHE") or Path(env["HF_HOME"]) / "hub").rglob("*"):  # both kinds: the model's files are in memory, so that no arm pays for the disk
        if "models--other" not in str(p) and p.is_file() and not p.is_symlink() and p.stat().st_size > 1 << 26:
            with open(p, "rb", buffering = 0) as f:
                while x := f.read(1 << 24): warm += len(x)
    return {"free_before": before, "took": took, "free_emptied": free, "warm_gb": round(warm / 1e9, 1), "free": wfp.free_pages_mib(), "available": winmem.mem()[0]}


def body(c, x, w):
    v, k = x["arm"][:2]; m, steps = MODELS[k]
    for n in ((1,) if v == "P" else (1, 2)):
        step(x, w, f"memory{n}", lambda: memory(v))
        for i in range(4):  # GitHub limits the runner's address: the engine's download fails
            if step(x, w, f"load{n}" + (f"_try{i + 1}" if i else ""), lambda: load(c, m)): break
            time.sleep(60); step(x, w, f"memory{n}", lambda: memory(v))
        for q, t in (("a", 0), ("b", 1), ("c", 2)): step(x, w, f"{n}{q}", lambda: {**pic(c, x, f"{n}{q}", ASK[t], steps), "free": __import__("core.inference.windows_free_pages", fromlist = ["x"]).free_pages_mib()})
        try: c.images_unload(); time.sleep(4)
        except Exception as e: x["unload"] = repr(e)[:200]


def stop(srv):
    if os.name == "nt": subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], capture_output = True); srv.wait(60); return
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception: srv.kill()


def helper(name, *args):
    f = open(tmp / f"{name}.log", "w"); q = subprocess.Popen([sys.executable, "-u", str(H / name), *args], stdout = f, stderr = subprocess.STDOUT, cwd = H, env = env)
    for _ in range(600):
        if "READY" in (tmp / f"{name}.log").read_text(errors = "replace"): return q
        if q.poll() is not None: break
        time.sleep(1)
    q.kill(); raise RuntimeError(f"{name}: " + (tmp / f"{name}.log").read_text(errors = "replace")[-600:])


TE = {"q4": "q4_k_m", "q8": "q8_0"}  # arm suffix: the engine's text encoder file, BF16 without one
def fetch():
    """Every large file before the first arm, so no arm downloads under the ballast."""
    ks = {x[1] for x in a.arms.split(",")}; want = [(MODELS[k][0]["model_path"], MODELS[k][0]["gguf_filename"]) for k in ks if "gguf_filename" in MODELS[k][0]]
    if any(len(x) == 2 and x[1] in "WTV" for x in a.arms.split(",")): want.append(("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"))
    if "Q" in ks: want.append(("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"))
    if "3" in ks: want.append(("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"))
    want += [("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")] if "L" in a.arms else []; want += [("unsloth/Qwen3-4B-GGUF", f"Qwen3-4B-{t.upper()}.gguf") for s, t in TE.items() if any(x.endswith(s) for x in a.arms.split(","))]
    for repo, f in want:
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); r.setdefault("fetch", []).append([repo, f, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()


def serve(arm, be):
    from studio_client import StudioClient
    small = False; x = {"arm": arm, "small": True, "steps": {}, "at_min": round((time.time() - T0) / 60, 1), "meter_file": str(out.with_name(f"meter_{arm}_{len(r['runs']) + 1}.jsonl"))}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; helpers = []; bs = tmp / f"ballast_{arm}.jsonl"
    try:
        if arm[0] in "CD" and not CFG: helpers.append(helper("gpu_hold.py", "--gib", str(pc(arm)["HOLD"]))); time.sleep(3); g = (W.rows() or [(0, {})])[-1][1]; x["held"] = int((g.get("Shared Usage", 0) + g.get("Dedicated Usage", 0)) / winmem.MIB)
        if True: helpers.append(helper("ballast.py", "--free", "34000", "--commit", "42000", "--state", str(bs)))
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be), *filter(None, [os.environ.get("R22V_PYDEPS")])]), R22V_METER = x["meter_file"], R22V_POOL = str(pc(arm)["POOL"] if small else 0), R22V_RAM = str(pc(arm)["RAM"] if small else 0), R22V_SHARED = str(pc(arm)["SHARED"]), R22V_HELD = str(x.get("held", 0)), **({"GPU_RESOURCE_CACHE_SIZE": str(pc(arm)["SHARED"] // 8)} if small and pc(arm)["RAM"] > 40000 else {}), UNSLOTH_SD_CPP_WINDOWS_ROCM = "1" if arm.endswith("r") else "0", **({"UNSLOTH_DIFFUSION_ENGINE": "sd_cpp"} if arm[0] == "E" else {}), **({"UNSLOTH_SD_CPP_TEXT_ENCODER_QUANT": TE[arm[2:]]} if arm[2:] in TE else {}), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        if arm[0] in "FP": e["UNSLOTH_DIFFUSION_WINDOWS_FREE_PAGES"] = "0"
        if arm[0] == "P": e["GGML_VK_PREFER_HOST_MEMORY"] = "1"
        srv = subprocess.Popen([sys.executable, str(H / "light_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); w = Watch(srv.pid)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(float(os.environ.get("R22V_SETTLE", "10"))); body(c, x, w)
        finally: x["server_exit_before_stop"] = srv.poll(); w.on = False; time.sleep(1); stop(srv)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:700]
    finally:
        for q in helpers: x.setdefault("helpers_alive", []).append(q.poll() is None); q.kill(); q.wait()
        g = tmp / "gpu_hold.py.log"
        if arm[0] in "CD" and g.exists(): x["holder"] = g.read_text(errors = "replace")[-400:]
        x["ballast"] = [json.loads(l) for l in bs.read_text().splitlines()] if bs.exists() else []
        x["driver_cache"] = next((m["check_error"].split()[2] for m in meter(x) if "driver cache" in str(m.get("check_error"))), None)
        L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l]
        x["events"] = [l[:1800] for l in L if KEEP.search(l)][:260]
        x["log_tail"] = [l[:400] for l in L][-60:]
        save(); print(json.dumps({k: v for k, v in x.items() if k not in ("events", "steps")})[:2500], flush = True); time.sleep(6)


try:
    if a.state == "head":
        r["facts"] = []
        for kb in ("",) if not CFG and "F" in a.arms else ():
            f = subprocess.run([sys.executable, str(H / "facts.py"), str(tmp / f"typeperf_facts{kb}.log")], capture_output = True, text = True, cwd = H, env = {**env, **({"GPU_RESOURCE_CACHE_SIZE": kb} if kb else {})}, timeout = 600); r["facts"] += ["cache " + (kb or "default")] + (f.stdout + f.stderr[-1500:]).splitlines()
        print("\n".join(r["facts"]), flush = True); save()
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"
        pass
        fetch()
        for arm in a.arms.split(","): serve(arm, base if arm[0] == "B" else head)
except Exception as e: r["error"] = repr(e)[:800]
W.stop(); r["min"] = round((time.time() - T0) / 60, 1); save()
try: out.with_name("typeperf.log").write_bytes((tmp / "typeperf.log").read_bytes())
except Exception: pass
print("done", r["min"], "min", r.get("error"))
