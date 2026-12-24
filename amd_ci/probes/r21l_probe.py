#!/usr/bin/env python3
"""The first load of a GGUF image model on a PC against the second one, over Studio's HTTP routes, everything on Auto: the first is placed without a recorded memory peak and streams the denoiser, the second reads the
peak of the first session. Arms: <model><m|p>, model Z = Z-Image-Turbo, B = Z-Image, K = FLUX.2 klein 9B, Q = Qwen-Image-2512, E = Qwen-Image-Edit 2511 with two pictures, all Q4_K_M; m = main, p = the change. R21L_GB: 0 = the card
as it is, else the GPU is presented as a card of that size and torch is limited to it."""
import argparse, base64, hashlib, io, json, os, re, secrets, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r21l"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--arms", default = "Zm"); p.add_argument("--gb", default = "16"); p.add_argument("--marker", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); LIM = float(os.environ.get("R21L_LIMIT_MIN", "135")); r = {"state": a.state, "runs": []}
tmp = Path(os.environ.get("R21L_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r21l"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r21l-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = os.environ.get("R21L_HF") or str(tmp / "hf"), HF_HUB_CACHE = (os.environ.get("R21L_HF") or str(tmp / "hf")) + "/hub", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
CFG = json.loads(os.environ.get("R21L_CFG") or "{}")  # a tiny local model for a dry run
E2 = CFG.get("edit") or dict(model_path = "unsloth/Qwen-Image-Edit-2511-GGUF", gguf_filename = "qwen-image-edit-2511-Q4_K_M.gguf")
FULL = CFG.get("edit") or dict(model_path = "Qwen/Qwen-Image-Edit-2511")
Q21 = dict(model_path = "unsloth/Qwen-Image-2.1-GGUF", gguf_filename = CFG.get("q21", "qwen-image-2.1-Q4_K_M.gguf"))
SIDE, STEPS = CFG.get("side", 1024), CFG.get("steps", 4)
PICS = ["A small brown teddy bear with a red scarf, standing, full body, plain light grey background, studio photo.", "A blue ceramic cup with white dots on a plain white background, product photo.", "A cozy living room with a green sofa, a wooden table and a tall window, evening light, photo."]
ASK = "The teddy bear from image 1 sits on the green sofa in the room of image 3 and holds the blue cup from image 2."
KEEP = re.compile(r"diffusion\.(loaded|transformer_quant|load_failed|memory|speed|offload|generate|plan|cfg)|r21l meter|out of memory|OutOfMemory|Traceback|streaming|resident", re.I)


def step(x, name, call):
    """One named step: the error of a refused request is a result here, not the end of the run."""
    if (time.time() - T0) / 60 > LIM: x["steps"][name] = {"skipped": "time limit"}; save(); return
    t = time.time(); v = x["steps"][name] = {}; n = len(meter(x))
    try: v.update(call() or {})
    except Exception as e: v["error"] = str(getattr(e, "detail", e))[:900]
    v["s"] = round(time.time() - t, 1); rows = meter(x)[n:]
    if rows: v["meter"] = rows
    print(x["arm"], name, json.dumps(v)[:1500], flush = True); save()


def meter(x): f = Path(x["meter_file"]); return [json.loads(l) for l in f.read_text(encoding = "utf-8").splitlines()] if f.exists() else []
def load(c, m, **kw):
    c.images_load(**m, timeout = 5400, poll = 0.5, **kw); s = c.images_status()
    return {k: s.get(k) for k in ("loaded", "engine", "device", "dtype", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "speed_mode", "attention_backend", "generation_defaults")}


def pic(c, x, name, prompt, n = 0, size = None, keep = None, **kw):
    from PIL import Image
    f = dict(width = SIDE, height = SIDE, steps = STEPS, seed = 42); f.update(kw)
    if n:
        def src(i):
            im = Image.open(out.with_name(f"input_{i + 1}.png")).convert("RGB"); im = im.resize((size, size), Image.LANCZOS) if size else im
            b = io.BytesIO(); im.save(b, "PNG"); return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        f.update(workflow = "edit", init_image = src(0), reference_images = [src(i) for i in range(1, n)] or None)
    d = c.images_file(c.images_generate(prompt, timeout = 3000, **f)["images"][0]["id"]); im = Image.open(io.BytesIO(d)).convert("RGB"); (out.with_name(keep) if keep else out.with_name(f"{x['arm']}_{name}.png")).write_bytes(d)
    return {"px": hashlib.sha256(im.tobytes()).hexdigest()[:16], "size": im.size}


MODELS = {"Z": (dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q4_K_M.gguf"), dict(steps = 8, guidance = 0.0)), "B": (dict(model_path = "unsloth/Z-Image-GGUF", gguf_filename = "z-image-Q4_K_M.gguf"), dict(steps = 8, guidance = 4.0)), "K": (dict(model_path = "unsloth/FLUX.2-klein-9B-GGUF", gguf_filename = "flux-2-klein-9b-Q4_K_M.gguf"), dict(steps = 4, guidance = 1.0)),
          "Q": (dict(model_path = "unsloth/Qwen-Image-2512-GGUF", gguf_filename = "qwen-image-2512-Q4_K_M.gguf"), dict(steps = 8, guidance = 4.0)), "E": (E2, dict(steps = 8, guidance = 4.0))}
WORDS = ["A red bicycle leaning against a stone wall covered in ivy, morning light.", "A small harbor with three wooden boats and a lighthouse on a hill.", "A bowl of ramen with steam on a dark wooden table, top view.", "An old library with a spiral staircase and warm lamps."]


def sources():
    """Two drawn input pictures: speed and memory do not depend on what they show."""
    from PIL import Image, ImageDraw
    for i, col in enumerate(((190, 60, 40), (40, 90, 200)), 1):
        im = Image.linear_gradient("L").resize((1024, 1024)).convert("RGB"); d = ImageDraw.Draw(im); d.ellipse((260, 260, 760, 760), fill = col); im.save(out.with_name(f"input_{i}.png"))


def sessions(c, x):
    m, kw = MODELS[x["arm"][0]]; n = 2 if x["arm"][0] == "E" else 0; sources(); steps = CFG.get("steps", kw["steps"])
    def pics(tag, k): [step(x, f"{tag}_{i}", lambda i = i: pic(c, x, f"{tag}_{i}", ("Put the shape of image 2 beside the shape of image 1. " if n else "") + WORDS[i], n, guidance = kw["guidance"], steps = steps, seed = 42 + i)) for i in range(k)]
    step(x, "load_1", lambda: load(c, m)); pics("first", 4); step(x, "unload", lambda: c.images_unload() and None); step(x, "load_2", lambda: load(c, m)); pics("second", 4)
    if x["arm"][0] in "ZBK": step(x, "batch", lambda: pic(c, x, "batch", WORDS[1], 0, guidance = kw["guidance"], steps = steps, seed = 50, batch_size = 4)); step(x, "after_batch", lambda: pic(c, x, "after_batch", WORDS[1], 0, guidance = kw["guidance"], steps = steps, seed = 43))
    step(x, "large", lambda: pic(c, x, "large", WORDS[0], n, guidance = kw["guidance"], steps = 2, width = 1536, height = 1536, size = 1536 if n else None))


def stop(srv):
    try: os.killpg(srv.pid, signal.SIGTERM); srv.wait(60)
    except Exception:
        try: os.killpg(srv.pid, signal.SIGKILL)
        except Exception: pass


def serve(arm, be, body, gb = 0, **kw):
    global home; home = tmp / f"home_{arm}"; home.mkdir(parents = True, exist_ok = True); env["UNSLOTH_STUDIO_HOME"] = str(home); fresh[0] = True  # a new home: no recorded peak
    from studio_client import StudioClient
    x = {"arm": arm, "card_gb": gb, "steps": {}, "at_min": round((time.time() - T0) / 60, 1), "meter_file": str(out.with_name(f"meter_{arm}.jsonl"))}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R21L_PYDEPS")])]), R21L_METER = x["meter_file"], R21L_CARD_GB = str(gb), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
    srv = subprocess.Popen([sys.executable, str(H / "measured_server.py"), "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(400):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(1)
        c.login(); time.sleep(float(os.environ.get("R21L_SETTLE", "8"))); body(c, x, **kw)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:700]
    finally:
        time.sleep(1); stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]
        x["events"] = [l[:500] for l in L if KEEP.search(l)][:220]
        if x.get("error") or not meter(x): x["log_tail"] = [l[:300] for l in L][-25:]
        save(); print(json.dumps({k: v for k, v in x.items() if k not in ("events", "steps")})[:2000], flush = True); time.sleep(4)


GB = float(os.environ.get("R21L_GB", a.gb))
ARMS = {k + t: ("head" if t == "p" else "base", sessions, {"gb": GB}) for k in MODELS for t in "mp"}
try:
    import torch
    r["torch"] = torch.__version__; r["hip"] = str(torch.version.hip); r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["gpu_total_mib"] = torch.cuda.get_device_properties(0).total_memory >> 20 if torch.cuda.is_available() else None
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = {"head": head, "base": base}
        mf, _, mt = a.marker.partition("="); r["trees"] = {k: mt in (d / "core/inference" / mf).read_text(encoding = "utf-8") for k, d in trees.items()} if mf else {}
        for arm in a.arms.split(","): t, body, kw = ARMS[arm[:2]]; serve(arm, trees[t], body, **kw)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
