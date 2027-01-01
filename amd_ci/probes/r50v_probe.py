#!/usr/bin/env python3
"""The native engine in an install without PyTorch, on Studio's own server: the same pictures with the text encoder in 4, 8 and 16 bits.
An arm is MODEL FILE:ENCODER, for example Q4_K_M:4. Each arm is one fresh server: load, one picture per prompt, then the last prompt again with another seed."""
import argparse, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, threading, time
from pathlib import Path
import psutil
H = Path(__file__).resolve().parent / "r50v"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True)
p.add_argument("--model", default = "turbo"); p.add_argument("--arms", default = "Q4_K_M:4,Q4_K_M:8"); p.add_argument("--prompts", default = "0,1"); p.add_argument("--steps", type = int, default = 0); p.add_argument("--limit", type = float, default = 60)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "model": a.model, "runs": []}; mins = lambda: (time.time() - T0) / 60
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r50v"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r50v-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: (out.parent.mkdir(parents = True, exist_ok = True), out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")); save()
MODEL = {"turbo": ("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-{}.gguf", 8), "base": ("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-{}.gguf", 25), "2512": ("unsloth/Qwen-Image-2512-GGUF", "qwen-image-2512-{}.gguf", 20)}[a.model]
ENC = ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", {"4": "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", "8": "Qwen2.5-VL-7B-Instruct-Q8_0.gguf", "16": "Qwen2.5-VL-7B-Instruct-BF16.gguf"}) if a.model == "2512" else ("unsloth/Qwen3-VL-8B-Instruct-GGUF", {"4": "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf", "8": "Qwen3-VL-8B-Instruct-Q8_0.gguf", "16": "Qwen3-VL-8B-Instruct-BF16.gguf"})
SWITCH = {"4": "q4_k_m", "8": "q8_0", "16": "bf16"}; STEPS = a.steps or MODEL[2]
ASK = ["A chalkboard menu in a small cafe that says FRESH COFFEE 2.50 and below it APPLE CAKE 3.20, photo", "A hand-written note on a wooden desk that reads: Buy milk, call Anna, water the plants",
 "A shop window at night with the word BAKERY in blue neon letters, wet street, reflections", "A wooden signpost in the mountains with three arrows: LAKE 2 km, SUMMIT 5 km, HUT 1 km, sunny day",
 "A red fox standing in fresh snow, morning light, photograph", "Portrait of an old fisherman with a white beard and a blue knitted cap, studio light", "Three glass bottles on a wooden shelf: the left one green, the middle one red, the right one blue and empty",
 "A street in Lisbon with a yellow tram and a woman with a red umbrella, rainy evening", "A cat sleeping on a windowsill beside a stack of seven books, watercolour", "An isometric drawing of a tiny kitchen with a round table, two chairs and a green fridge, pastel colours",
 "An astronaut riding a white horse on the moon, earth in the background, wide shot", "A bowl of ramen with half an egg, seaweed and two slices of pork, seen from above, dark table"]
PICK = [int(x) for x in a.prompts.split(",")]
KEEP = re.compile(r"sd_cpp\.|conditioning cache hit|get_learned|sampling completed|decode_first|generate_image completed|loading tensors completed|Traceback|out of memory|memory|mmap", re.I)


class Watch(threading.Thread):
    """Peak memory of the engine process: resident RAM, and what the graphics driver counts for it."""
    def __init__(self, pid): super().__init__(daemon = True); self.pid, self.on, self.top, self.now = pid, True, {}, {}; self.start()
    def look(self):
        for k in psutil.Process(self.pid).children(recursive = True):
            if not k.name().startswith("sd-"): continue
            v = {}; st = Path(f"/proc/{k.pid}/status").read_text()
            for name in ("VmHWM", "RssAnon", "RssFile", "RssShmem"): v[name] = int(re.search(rf"{name}:\s+(\d+)", st).group(1)) >> 10
            seen = {}
            for f in Path(f"/proc/{k.pid}/fdinfo").iterdir():
                try: t = f.read_text()
                except OSError: continue
                if "drm-client-id" in t: seen[re.search(r"drm-client-id:\s*(\S+)", t).group(1)] = {n: int(z) >> 10 for n, z in re.findall(r"drm-(?:memory|total)-(vram|gtt):\s*(\d+) KiB", t)}
            for m in seen.values():
                for n, z in m.items(): v[n] = v.get(n, 0) + z
            v["card"] = v.get("vram", 0) + v.get("gtt", 0); v["all"] = v["card"] + v["RssAnon"]; self.now = v
            for n, z in v.items(): self.top[n] = max(self.top.get(n, 0), z)
    def run(self):
        while self.on:
            try: self.look()
            except Exception as e: self.error = repr(e)[:200]
            time.sleep(0.25)


def ids(c): g = c.images_gallery(limit = 5); return [i["id"] for i in (g.get("images") or g.get("items") or [])]


def draw(c, i, seed, name):
    from PIL import Image
    old = ids(c); t = time.time(); c.images_generate(ASK[i], timeout = 3000, width = 1024, height = 1024, steps = STEPS, seed = seed, batch_size = 1); s = round(time.time() - t, 2)
    new = [k for k in ids(c) if k not in old]; d = c.images_file(new[0]); out.with_name(name + ".png").write_bytes(d); return {"seconds": s, "px": hashlib.sha256(Image.open(io.BytesIO(d)).convert("RGB").tobytes()).hexdigest()[:16]}


def body(c, x, srv, w, log):
    f, e = x["arm"].split(":")
    def step(name, call):
        if mins() > a.limit: x["steps"][name] = {"skipped": "time limit"}; return {"error": "time"}
        t = time.time(); at = log.stat().st_size
        try: v = call() or {}
        except Exception as q: v = {"error": str(getattr(q, "detail", q))[:900]}
        v["s"] = round(time.time() - t, 2); txt = log.read_bytes()[at:].decode("utf-8", "replace"); v["encode"] = re.findall(r"get_learned_condition completed[^\n]*?([\d.]+)\s*(m?s)\b", txt); v["sampling"] = re.findall(r"sampling completed[^\n]*?([\d.]+)\s*(m?s)\b", txt); v["now"] = dict(w.now)
        x["steps"][name] = v; print(x["arm"], name, json.dumps(v)[:700], round(mins(), 1), flush = True); save(); return v
    def load():
        c.images_load(MODEL[0], gguf_filename = MODEL[1].format(f), timeout = 3000, poll = 0.25); s = c.images_status(); return {k: s.get(k) for k in ("loaded", "engine", "device", "gguf_filename", "offload_policy", "cpu_offload", "speed_mode", "generation_defaults")}
    if step("load", load).get("error"): return
    tag = f"{a.model}_{f}_{e}_{x['n']}"
    for i in PICK: step(f"p{i}", lambda: draw(c, i, 1000 + i, f"{tag}_p{i}"))
    step("same", lambda: draw(c, PICK[-1], 2000 + PICK[-1], f"{tag}_same"))
    x["argv"] = [" ".join(Path(z).name if "/" in z else z for z in k.cmdline())[:900] for k in psutil.Process(srv.pid).children(recursive = True) if k.name().startswith("sd-")]


def end(srv):
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, s); srv.wait(60); return
        except Exception: pass


def fetch():
    want = [(MODEL[0], MODEL[1].format(f)) for f in dict.fromkeys(x.split(":")[0] for x in a.arms.split(","))] + [(ENC[0], ENC[1][e]) for e in dict.fromkeys(x.split(":")[1] for x in a.arms.split(","))]
    for repo, f in want:
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); r.setdefault("fetch", []).append([repo, f, q.returncode, round(time.time() - t, 1), (q.stdout + q.stderr)[-300:] if q.returncode else ""]); print("fetch", r["fetch"][-1], flush = True); save()
        if q.returncode: raise RuntimeError(f"fetch {f}")


def warm(arm):
    """Read the files of this arm once, so that a load finds them in RAM."""
    f, e = arm.split(":"); n = 0; t = time.time(); names = {MODEL[1].format(f), ENC[1][e]}
    for q in (tmp / "hf/hub").glob("models--*/snapshots/*/**/*"):
        if q.is_file() and (q.name in names or "vae" in q.name or "mmproj" in q.name):
            with open(q, "rb", buffering = 0) as h:
                while b := h.read(1 << 24): n += len(b)
    return [round(n / 2**30, 2), round(time.time() - t, 1)]


def serve(arm, be):
    from studio_client import StudioClient
    x = {"arm": arm, "n": len(r["runs"]) + 1, "at_min": round(mins(), 1), "steps": {}}; r["runs"].append(x); lp = tmp / f"server_{x['n']}.log"
    try:
        x["read_gib_s"] = warm(arm); x["ram"] = [psutil.virtual_memory().total >> 20, psutil.virtual_memory().available >> 20]; x["busy"] = os.getloadavg()[0]
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, UNSLOTH_SD_CPP_TEXT_ENCODER_QUANT = SWITCH[arm.split(":")[1]], PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be)]), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        srv = subprocess.Popen([sys.executable, str(H / "light_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True); w = Watch(srv.pid)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(8); body(c, x, srv, w, lp)
        finally: w.on = False; x["peak_mib"] = w.top; x["watch_error"] = getattr(w, "error", None); end(srv)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:700]
    finally:
        L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").replace("\r", "\n").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l]
        x["events"] = [l[:420] for l in L if KEEP.search(l)][:160]; x["log_tail"] = [l[:300] for l in L][-40:]; save(); print(arm, x.get("error"), x.get("argv"), x.get("peak_mib"), flush = True); time.sleep(3)


try:
    if a.state == "head":
        be = Path(os.path.abspath(a.checkout)) / "studio" / "backend"
        if "_qwen21_text_encoder" not in (be / "core/inference/diffusion_families.py").read_text(encoding = "utf-8"): raise RuntimeError("wrong tree")
        fetch()
        for arm in a.arms.split(","): serve(arm, be)
    else: r["skipped"] = True
    r["done"] = True
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round(mins(), 1); save(); print("done", r["min"], "min", r.get("error"), flush = True)
