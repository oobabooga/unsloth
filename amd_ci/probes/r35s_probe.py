#!/usr/bin/env python3
"""Whole clips through Studio: the LoRA of a loaded LTX-2.5 GGUF is changed, base tree against the patched one, one server per tree. --plan base,patch"""
import argparse, glob, hashlib, json, os, re, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r35s"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 80); p.add_argument("--size", default = "768x512x49"); p.add_argument("--fetched", action = "store_true"); p.add_argument("--int8", action = "store_true"); p.add_argument("--small", action = "store_true")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
WIN = os.name == "nt"; tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r35s"; tmp.mkdir(parents = True, exist_ok = True); pw = "r35s-" + secrets.token_hex(8); O = out.parent / "r35s"; O.mkdir(exist_ok = True); head = Path(os.path.abspath(a.checkout)); base = head.parent / "base"
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
REPO, GGUF = "unsloth/LTX-2.5-GGUF", "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf"; w, h, n = map(int, a.size.split("x"))
A, B = "TheDivergentAI/LTX2.5-Turbo-Distill-8step-LoRA:ltx25_turbo_distill_8step_r128.safetensors", "AInVFX/ainvfx-fluid:ltx-2.5/ainvfx-fluid.safetensors"
C = "WepeNerd/LTX-Ripple:LTX25_Ripple_v11.safetensors"
LORAS = [("a", [(A, 1.0)]), ("a_", None), ("b", [(B, 1.0)]), ("b_", None), ("ab", [(A, 1.0), (B, 0.8)]), ("ab_", None), ("a2", [(A, 1.0)]), ("b2", [(B, 1.0)]), ("ab2", [(A, 1.0), (B, 0.8)])]
if a.small: LORAS = [("c", [(C, 1.0)]), ("c_", None), ("b", [(B, 1.0)]), ("b_", None), ("cb", [(C, 1.0), (B, 0.8)]), ("cb_", None), ("b2", [(B, 0.7)])]
JOBS = [(q, l, (w, h, n)) for q, l in LORAS]; LOAD = (REPO, dict(gguf_filename = GGUF))
if a.int8:  # the cost of a new clip size: one load, then sizes and lengths by turns
    LOAD = ("Lightricks/LTX-2.5-Diffusers", dict(transformer_quant = "int8")); JOBS = [("s1", [], (1280, 704, 121)), *((q, None, z) for q, z in (("s2", (1280, 704, 121)), ("s3", (1280, 704, 121)), ("t1", (960, 512, 121)), ("t2", (960, 512, 121)), ("s4", (1280, 704, 121)), ("u1", (1280, 704, 145)), ("u2", (1280, 704, 145))))]
PROMPT = "Water pours over a stone fountain in a sunny courtyard, a woman in a red dress walks past it, birds sing."
files = lambda: sorted(f for q in ("*turbo_distill_8step_r128.safetensors", "*ainvfx-fluid.safetensors", "*Ripple_v11.safetensors") for f in glob.glob(str(tmp / "hf/hub/**" / q), recursive = True))
sha = lambda f: hashlib.file_digest(open(f, "rb"), "sha256").hexdigest()


def held():  # share of each LoRA file that is in the RAM (pages the system keeps), None when it cannot be asked
    try: return {q["file"].rsplit("/", 1)[-1][:12]: round(int(q["res"]) / max(1, int(q["size"])), 2) for q in json.loads(subprocess.run(["fincore", "-J", "-b", *files()], capture_output = True, text = True, timeout = 30).stdout)["fincore"]}
    except Exception: return None


def stop(srv):
    if WIN: subprocess.run(["taskkill", "/F", "/T", "/PID", str(srv.pid)], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL); srv.wait(60); return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


class Mem(threading.Thread):
    """GPU memory in use (the driver's own counters, or nvidia-smi) and the least available RAM, 5 times a second."""
    def __init__(s): super().__init__(daemon = True); s.on = True; s.now = 0; s.nv = shutil.which("nvidia-smi"); s.reset()
    def reset(s): s.gpu, s.ram = 0, 1 << 60
    def run(s):
        import psutil
        while s.on:
            g = 0
            for f in glob.glob("/sys/class/drm/card*/device/mem_info_*_used"):
                if "vis" not in f:
                    try: g += int(open(f).read())
                    except OSError: pass
            if s.nv and not g:
                try: g = int(subprocess.run([s.nv, "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output = True, text = True, timeout = 20).stdout.split()[0]) << 20
                except Exception: pass
            s.gpu, s.ram, s.now = max(s.gpu, g), min(s.ram, psutil.virtual_memory().available), g; time.sleep(0.2)


def rss(p):  # a helper can end between the list and the question
    try: return round(p.memory_info().rss / 1e9, 2)
    except Exception: return None


def serve(tree):
    from studio_client import StudioClient
    import psutil
    x = {"name": tree, "clips": []}; r["runs"].append(x); lp = tmp / f"server_{len(r['runs'])}_{tree}.log"; be = {"base": base, "patch": head, "static": head, "dynamic": head.parent / "dynamic"}[tree] / "studio" / "backend"
    if (time.time() - T0) / 60 > a.lim: x["error"] = "no time left"; save(); return
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    uh = tmp / f"user_{len(r['runs'])}"; (uh / "studio").mkdir(parents = True, exist_ok = True)
    e = dict(env, HF_ENDPOINT = hubpin.start(), PYTHONPATH = os.pathsep.join([str(H / "hook"), str(be)]), UNSLOTH_STUDIO_HOME = str(uh / "studio"), UNSLOTH_STUDIO_PASSWORD = pw, **({} if WIN else {"HOME": str(uh), "XDG_CACHE_HOME": str(uh / ".cache")}))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, **({} if WIN else {"start_new_session": True}))
    log = lambda: lp.read_text(encoding = "utf-8", errors = "replace"); mem = Mem(); mem.start()
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        if len(r["runs"]) == 1 and not a.fetched:  # every file is on the disk before the first timed load
            t = time.time(); c.video_load(REPO, gguf_filename = GGUF, loras = [{"id": i, "weight": 1.0} for i in ((C, B) if a.small else (A, B))], timeout = 3000, poll = 0.5); x["fetch_s"] = round(time.time() - t, 1); c.video_unload(); r["sha_before"] = {os.path.basename(f): sha(f) for f in files()}; save()
        elif len(r["runs"]) == 1 and not a.int8: r["sha_before"] = {os.path.basename(f): sha(f) for f in files()}; save()
        for f in files(): sha(f)  # both arms start with the LoRA files read once
        for name, loras, (w, h, n) in JOBS:
            y = {"clip": name}; x["clips"].append(y); mem.reset(); y["held_in_ram"] = held() if loras is not None else None; before = len(log()); t = time.time()
            if loras is not None:
                c.video_load(LOAD[0], **LOAD[1], **({"loras": [{"id": i, "weight": v} for i, v in loras]} if loras else {}), timeout = 2700, poll = 0.1); y["ready_s"] = round(time.time() - t, 2)
                st = c.video_status(); y["held"] = [(q["id"][-24:], q["weight"]) for q in st.get("baked_lora_specs") or []]; y["change_in_place"] = st.get("lora_change_in_place"); y["policy"] = st.get("offload_policy"); y["speed"] = str(st.get("speed_optims"))[:600]
            t2 = time.time()  # the helper that builds the VAE's kernels holds card memory of its own (lin6): the clip starts after it
            while time.time() - t2 < 420 and log().count("vae_prebuild: building") > log().count("vae_prebuild: child exited"): time.sleep(0.5)
            y["helper_wait_s"] = round(time.time() - t2, 1); mem.reset()
            ph = []; c.video_generate(PROMPT, seed = 7, steps = 8, width = w, height = h, num_frames = n); t1 = time.time()
            while True:
                q = c.video_generate_progress(timeout = 300)
                if not ph or ph[-1][:2] != (q.get("phase"), q.get("step")): ph.append((q.get("phase"), q.get("step"), round(time.time() - t1, 2)))
                if not q.get("active") and (q.get("phase") in ("completed", "failed", "cancelled") or q.get("error")): break
                if time.time() - t1 > 1800 or srv.poll() is not None: raise RuntimeError("clip timeout or server gone")
                time.sleep(0.1)
            if q.get("phase") != "completed": raise RuntimeError(f"clip {q.get('phase')}: {q.get('error')}")
            kids = [psutil.Process(srv.pid), *psutil.Process(srv.pid).children(recursive = True)]  # noqa
            y.update(clip_s = round(time.time() - t1, 2), total_s = round(time.time() - t - y["helper_wait_s"], 2), phases = ph, gpu_peak_gb = round(mem.gpu / 1e9, 2), gpu_after_gb = round(mem.now / 1e9, 2), ram_least_gb = round(mem.ram / 1e9, 2), ram_after_gb = round(psutil.virtual_memory().available / 1e9, 2), rss_gb = [x for x in map(rss, kids) if x][:4])
            y["log"] = [l[:260] for l in log()[before:].splitlines() if re.search(r"SWAPTIME|lora_swap|lora_bake|lora_strength|resident|memory plan|denoise peak|ompil|freed heap|loading the model instead", l)][:20]
            (O / f"{x['name']}{len(r['runs'])}_{name}.mp4").write_bytes(c.video_file(q["video"]["id"])); print(x["name"], json.dumps(y), flush = True); save()
        x["may_move"] = {}
        for f in files():  # only the file of a LoRA that is still held may be in use
            real = os.path.realpath(f)
            try: os.rename(real, real + ".x"); os.rename(real + ".x", real); x["may_move"][os.path.basename(f)] = True
            except OSError as ex: x["may_move"][os.path.basename(f)] = str(ex)[:120]
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        mem.on = False; stop(srv); L = [l for l in log().splitlines() if "assword" not in l and pw not in l] if lp.exists() else []; (O / f"server_{len(r['runs'])}_{tree}.log").write_text("\n".join(l[:900] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", tree, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch; r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); print(json.dumps(r), flush = True); assert (base / "studio").is_dir(), base
    for t in a.plan.split(","): serve(t)
    r["sha_after"] = {os.path.basename(f): sha(f) for f in files()}; r["files_same"] = a.int8 or len(r["sha_after"]) >= 2 and r["sha_after"] == r.get("sha_before")
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", "files_same", r.get("files_same"), r.get("error"))
