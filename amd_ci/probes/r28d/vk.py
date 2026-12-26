"""MiniMax-H3 GGUF video through a real Studio server on a PC whose PyTorch is CPU-only: A = main, B = main + head.diff, same engine pin.
usage: vk.py short|long     env: W, ART, BASE_SHA, BUDGET_MIN (as pinab.py, whose set-up is used)"""
import gzip, json, os, re, secrets, signal, socket, subprocess, sys, threading, time, urllib.error, urllib.request
from pathlib import Path
os.environ.setdefault("ACC", "vulkan"); HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import pinab as P, hubpin  # noqa: E402
WIN, W, ART, T0 = P.WIN, P.W, P.ART, time.time(); LIMIT = P.BUDGET; RES = []; LIVE = []; DRY = os.environ.get("R28D_DRY"); HUB = [None]; LLAMA = [None]
H3, H3F = "unsloth/MiniMax-H3-GGUF", "minimax_h3_fl2va_pruned-Q4_K.gguf"; Z, ZF = "unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"
CHAT = {"model_path": "unsloth/Qwen3-4B-GGUF", "gguf_variant": "Q4_K_M", "max_seq_length": 8192}
PROMPT = "A red fox running through a snowy forest at dawn, cinematic, 35mm film. Soft wind and footsteps in the snow."
SEEN = re.compile(r"ggml_vulkan: \d+ = [^\n]{0,180}|no GPU devices[^\n]{0,60}|video\.h3_vulkan_card[^\n]{0,200}|video\.h3_native_memory_fit[^\n]{0,200}|out of memory[^\n]{0,120}|ErrorDeviceLost[^\n]{0,80}|CM1 [^\n]{0,80}")


def log(*a): print(f"[{time.time()-T0:7.0f}s]", *a, flush=True)


def save(): (ART / "r28d.json").write_text(json.dumps(RES, indent=1))


def avail():
    if not WIN: return int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1]) >> 10
    import ctypes
    class M(ctypes.Structure): _fields_ = [("l", ctypes.c_uint32), ("load", ctypes.c_uint32), *((f"f{i}", ctypes.c_uint64) for i in range(7))]
    m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.f1 >> 20


def busy():
    v = []
    for f in Path("/sys/class/drm").glob("card*/device/gpu_busy_percent") if not WIN else ():
        try: v.append(int(f.read_text()))
        except (OSError, ValueError): pass
    return max(v) if v else None


class Watch(threading.Thread):
    """lowest free RAM, card memory, how busy the card is"""
    def __init__(s): super().__init__(daemon=True); s.go, s.low, s.b, s.g = True, avail(), [], 0; s.start()

    def run(s):
        while s.go:
            s.low = min(s.low, avail()); b = busy(); s.b += [b] if b is not None else []; s.g = max(s.g, P.amd() >> 20 if not WIN else 0); time.sleep(.3)

    def end(s): s.go = False; s.join(5); return {"lowest_free_ram_mb": s.low, "gpu_busy_mean": round(sum(s.b) / len(s.b), 1) if s.b else None, "gpu_mb": s.g}


def engine(home):
    """the installed engine files: another time stamp = installed again"""
    return sorted((str(p.relative_to(home)), p.stat().st_mtime_ns, p.stat().st_size) for p in home.rglob("sd-cli*") if p.is_file() and p.name in ("sd-cli", "sd-cli.exe"))


def hf_mb(): return sum(p.stat().st_size for p in (W / "hf").rglob("*") if p.is_file() and not p.is_symlink()) >> 20 if (W / "hf").exists() else 0


def took(p, x):
    v = [float(a) / (1000 if u == "ms" else 1) for a, u in re.findall(p + r" completed, taking ([0-9.]+) ?(m?s)", x)]; return round(sum(v), 2) if v else None


class Srv:
    def __init__(s, arm, name, fetch=False):
        s.arm, s.name, s.steps = arm, name, []; s.home = W / f"home_{arm}"; s.home.mkdir(parents=True, exist_ok=True); tree = W / f"tree_{arm}/studio/backend"; pwf = s.home / "kit_pw"; first = not pwf.exists(); s.pw = "r28d-" + secrets.token_urlsafe(10) if first else pwf.read_text()
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
        env = {k: v for k, v in P.NOSECRET.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE") and not k.startswith(("UNSLOTH_", "HF_HUB_OFFLINE"))}
        env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", UNSLOTH_STUDIO_HOME=str(s.home), UNSLOTH_DISABLE_AUTO_UPDATES="1", HF_HOME=str(W / "hf"), HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                   HF_HUB_DISABLE_TELEMETRY="1", LOG_LEVEL="DEBUG", HF_ENDPOINT=HUB[0] if fetch and HUB[0] else "https://huggingface.co")
        if first: env["UNSLOTH_STUDIO_PASSWORD"] = s.pw
        if LLAMA[0]: env["UNSLOTH_LLAMA_CPP_PATH"] = LLAMA[0]
        s.base, s.tok = f"http://127.0.0.1:{port}", None; s.lp = W / f"{name}.log"; s.rec = {"server": name, "arm": arm, "steps": s.steps}; RES.append(s.rec); s.hf0 = hf_mb()
        own = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
        s.p = subprocess.Popen([str(P.vpy()), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd=tree, env=env, stdout=open(s.lp, "w", encoding="utf-8"), stderr=subprocess.STDOUT, **own); LIVE.append(s); t = time.time()
        while True:
            if s.p.poll() is not None or time.time() - t > 900: raise RuntimeError("server did not start: " + s.lp.read_text(encoding="utf-8", errors="replace")[-2500:])
            try: s.j("GET", "/api/health", timeout=10); break
            except Exception: time.sleep(1)  # noqa: BLE001
        s.login(); pwf.write_text(s.pw); log("SERVER", name, "up", round(time.time() - t), "s")

    def j(s, m, path, b=None, timeout=1800, raw=False):
        if s.tok and time.time() - s.since > 1500: s.tok = None; s.login()   # Studio's login ends after an hour
        h = {"Content-Type": "application/json", **({"Authorization": "Bearer " + s.tok} if s.tok else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(s.base + path, None if b is None else json.dumps(b).encode(), h, method=m), timeout=timeout) as q: d = q.read(); return d if raw else json.loads(d)
        except urllib.error.HTTPError as e: raise RuntimeError(f"{m} {path} {e.code}: {e.read()[:900].decode(errors='replace')}") from None

    def login(s):
        o = s.j("POST", "/api/auth/login", {"username": "unsloth", "password": s.pw}); s.tok, s.since = o["access_token"], time.time()
        if o.get("must_change_password"): n = s.pw + "X1"; s.j("POST", "/api/auth/change-password", {"current_password": s.pw, "new_password": n}); s.pw = n; s.login()

    def step(s, what, fn):
        if time.time() - T0 > LIMIT: raise RuntimeError("time limit of the job")
        w, t, pos = Watch(), time.time(), s.lp.stat().st_size; r = {"step": what}; s.steps.append(r)
        try: r.update(fn() or {})
        except Exception as e: r["error"] = f"{type(e).__name__}: {e}"[:1500]  # noqa: BLE001
        time.sleep(1); r.update(s=round(time.time() - t, 1), **w.end(), engine=engine(s.home))
        with open(s.lp, "rb") as f: f.seek(pos); x = f.read().decode("utf-8", "replace")
        r.update(sampling_s=took("sampling", x), decode_s=took("decode_first_stage", x), te_s=took("get_learned_condition", x), engine_installs=len(re.findall(r"^installed sd-cli -> ", x, re.M)), seen=sorted({m[:220] for m in SEEN.findall(x)})[:14])
        log("STEP", s.name, json.dumps(r)[:1900]); save(); return r

    def chat_state(s): st = s.j("GET", "/api/inference/status"); return {k: st.get(k) for k in ("active_model", "loaded", "resident_on_gpu", "resident_mib") if k in st}

    def _load(s, kind, body):
        t = time.time(); s.j("POST", f"/api/inference/{kind}/load", body); time.sleep(.5)
        while True:
            g = s.j("GET", f"/api/inference/{kind}/load-progress"); st = s.j("GET", f"/api/inference/{kind}/status")
            if g.get("phase") == "error" or g.get("error"): raise RuntimeError(f"load: {g.get('error')}")
            if st.get("loaded") and g.get("phase") in (None, "ready", "completed"): break
            if s.p.poll() is not None: raise RuntimeError("server died")
            if time.time() - t > 4200: raise RuntimeError("load timeout")
            time.sleep(.5)
        return {"load_s": round(time.time() - t, 1), "chat": s.chat_state(), "status": {k: v for k, v in st.items() if k in ("device", "engine", "offload_policy", "memory_mode", "repo_id", "gguf_filename")}}

    def video(s): return s._load("video", {"model_path": H3, "gguf_filename": H3F})

    def image(s): return s._load("images", {"model_path": Z, "gguf_filename": ZF})

    def pic(s, name):
        o = s.j("POST", "/api/inference/images/generate", {"prompt": "a red fox sitting in fresh snow at dawn", "width": 512, "height": 512, "steps": 8, "guidance": 0.0, "seed": 42}, timeout=3600)
        (ART / f"{name}.png").write_bytes(s.j("GET", o["images"][0]["url"], raw=True)); return {}

    def clip(s, name, steps):
        s.j("POST", "/api/inference/video/generate", {"prompt": PROMPT, "seed": 42, "num_frames": 124, "steps": steps, "width": 864, "height": 480}); t, at = time.time(), {}
        while True:
            g = s.j("GET", "/api/inference/video/generate-progress", timeout=120); n = round(time.time() - t, 1)
            if g.get("active"): at.setdefault(f"{g.get('phase')} {g.get('step')}", n)
            if g.get("phase") in ("completed", "failed", "cancelled") or (g.get("error") and not g.get("active")): break
            if s.p.poll() is not None: raise RuntimeError("server died")
            if n > 5400: raise RuntimeError("clip timeout")
            time.sleep(.5)
        if g.get("phase") != "completed": raise RuntimeError(f"clip {g.get('phase')}: {g.get('error')}")
        f = ART / f"{name}.mp4"; f.write_bytes(s.j("GET", f"/api/inference/video/gallery/{g['video']['id']}/file", raw=True))
        q = subprocess.run([str(P.vpy()), str(HERE / "look.py"), str(f), str(ART / f"{name}.png")], capture_output=True, text=True); return {"clip_s": n, "at": at, "clip": q.stdout.strip() or q.stderr[-400:]}

    def chat(s):
        s.j("POST", "/api/inference/load", CHAT); t = time.time()
        while not s.j("GET", "/api/inference/status").get("active_model") and time.time() - t < 900: time.sleep(1)
        o = s.j("POST", "/v1/chat/completions", {"model": "default", "stream": False, "max_tokens": 32, "temperature": 0, "messages": [{"role": "user", "content": "What is the capital of France? /no_think"}]})
        return {"chat": s.chat_state(), "answer": json.dumps(o["choices"][0]["message"])[:200]}

    def end(s):
        if s not in LIVE: return
        LIVE.remove(s)
        if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(s.p.pid)], capture_output=True)
        else:
            for sig, w in ((signal.SIGTERM, 60), (signal.SIGKILL, 20)):
                try: os.killpg(s.p.pid, sig); s.p.wait(w); break
                except Exception: continue  # noqa: BLE001
        x = [ln for ln in s.lp.read_text(encoding="utf-8", errors="replace").splitlines() if s.pw not in ln and "assword" not in ln and "repack tensor" not in ln and "generate-progress" not in ln]
        s.rec["fetched_mb"] = hf_mb() - s.hf0
        with gzip.open(ART / f"{s.name}.log.gz", "wt", encoding="utf-8") as f: f.write("\n".join(x))
        save(); time.sleep(3)


def session(arm, name, body, fetch=False):
    try: s = Srv(arm, name, fetch); body(s)
    except Exception as e: RES.append({"server": name, "arm": arm, "error": f"{type(e).__name__}: {e}"[:2500]}); log("ERROR", name, e)  # noqa: BLE001
    finally:
        for x in list(LIVE): x.end()
        save()


def must_take(r):
    if (r.get("status") or {}).get("device") != "vulkan": raise RuntimeError("STOP: B did not take the card: " + json.dumps(r)[:900])


def short():
    def b(s): must_take(s.step("video load", s.video)); s.step("clip 2 steps", lambda: s.clip("short_B", 2))
    session("B", "short_B", b, True); session("A", "short_A", lambda s: s.step("video load", s.video), True)


def mixed(s):
    """picture, video, picture, then chat on the card before a video"""
    B = s.arm != "A"; n = s.name; s.step("picture load 1", s.image); s.step("picture 1", lambda: s.pic(n + "_p1")); r = s.step("video load 1", s.video)
    if B: must_take(r); s.step("clip 2 steps", lambda: s.clip(n + "_v1", 2))
    s.step("picture load 2", s.image); s.step("picture 2", lambda: s.pic(n + "_p2")); s.j("POST", "/api/inference/images/unload"); s.step("chat load", s.chat); s.step("video load beside chat", s.video)
    if B: s.step("clip beside chat, 2 steps", lambda: s.clip(n + "_v2", 2))


def timed(tag):
    def f(s): s.step("video load", s.video); s.step("clip 4 steps", lambda: s.clip(tag, 4))
    return f


def long():
    session("B", "mix_B", mixed, True)
    if any("STOP" in str(x.get("error")) for x in RES): return
    session("A", "mix_A", mixed, True)
    for i, a in enumerate("BNAANB" if (W / "tree_N").exists() else "BAAB"): session(a, f"t{i}_{a}", timed(f"t{i}_{a}"))


def mix(): session("B", "mix_B", mixed, True); session("A", "mix_A", mixed, True)


def dry():
    def b(s): s.step("status", lambda: {"chat": s.chat_state(), "video": s.j("GET", "/api/inference/video/status").get("loaded")}); s.step("clip", lambda: s.clip("x", 2)); s.step("picture", lambda: s.pic("x"))
    session("B", "dry_B", b)


def main(mode):
    ART.mkdir(parents=True, exist_ok=True)
    if not DRY:
        P.host(); HUB[0] = hubpin.start(); P.setup(); v = subprocess.run([str(P.vpy()), "-c", "import torch;print(torch.__version__, torch.cuda.is_available())"], capture_output=True, text=True).stdout.strip(); log("TORCH", v); assert "False" in v, "VOID: this PyTorch sees a card: " + v
        if mode == "long" and (HERE / "pin.diff").stat().st_size:
            import shutil   # arm N = arm B with the engine build of pin.diff
            n = W / "tree_N"; shutil.copytree(W / "tree_B", n); f = W / "pin_lf.diff"; f.write_bytes((HERE / "pin.diff").read_bytes().replace(b"\r\n", b"\n")); P.sh(["git", "-C", n, "apply", "--whitespace=nowarn", "--exclude=studio/backend/tests/*", f])
            log("PINS", {a: re.findall(r'DEFAULT_TAG = "([^"]+)"', (W / f"tree_{a}/studio/install_sd_cpp_prebuilt.py").read_text(encoding="utf-8")) for a in "ABN"})
        if mode in ("long", "mix"):
            d = W / "llama"; x = subprocess.run([str(P.vpy()), str(W / "tree_A/studio/install_llama_prebuilt.py"), "--install-dir", str(d), "--llama-backend", "vulkan"], capture_output=True, text=True, env=dict(P.NOSECRET)); log("LLAMA rc", x.returncode, (x.stdout + x.stderr)[-500:]); LLAMA[0] = str(d) if x.returncode == 0 else None
    {"short": short, "long": long, "mix": mix, "dry": dry}[mode]()
    bad = [x for x in RES if x.get("error") or any(y.get("error") for y in x.get("steps", []))]; log("DONE bad =", len(bad), json.dumps(bad)[:1500]); return 1 if bad else 0


if __name__ == "__main__":
    try: sys.exit(main(sys.argv[1]))
    finally:
        for x in list(LIVE): x.end()
