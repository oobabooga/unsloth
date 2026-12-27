#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: pictures from photos on the native engine, main against the change, one server per model and tree."""
import argparse, base64, hashlib, io, json, os, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r35gh"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 75)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R35GH_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r35gh"; tmp.mkdir(parents = True, exist_ok = True); pw = "r35gh-" + secrets.token_hex(8); O = out.parent / "r35gh"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; TREE = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
SCH = dict(model_path = "unsloth/FLUX.1-schnell-GGUF", gguf_filename = "flux1-schnell-Q4_K_M.gguf", engine = "sd_cpp")
F3 = dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf", engine = "sd_cpp")
ZIT = dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q4_K_M.gguf", engine = "sd_cpp")
OIL = "an oil painting with thick brush strokes and warm colours"; UP = "A photo of a red fox sitting in the snow in front of a wooden cabin with a lit window at dusk"; TR = "A photo of a red fox wearing a red knitted scarf around its neck, sitting in the snow in front of a wooden cabin with a lit window at dusk"
# a case: name, photo, side of the photo, prompt, steps, seed, strength, enlarge by, noise levels
G = [(f"{p_}{int(s_ * 100)}", p_, 512, OIL, 4, 11, s_, None, None) for s_ in (0.75, 0.6, 1.0) for p_ in ("bridge", "fox")]
U = lambda steps, tag, lv: [(f"up{tag}_s{k}", "fox", 1024, UP, steps, k, 0.35, 2.0, lv) for k in (11, 12, 13)]
T = lambda steps, tag, lv: [(f"tr{tag}_s{k}", "fox", 1024, TR, steps, k, 0.6, None, lv) for k in (11, 12, 13)]
ARMS = {"g_base": ("base", SCH, G), "g_head": ("head", SCH, G), "f3": ("head", F3, U(16, "now", None) + U(16, "new", [0.6176, 0.4347, 0.0]) + T(16, "now", None) + T(16, "new", [0.8182, 0.7592, 0.6636, 0.4816, 0.0])), "zit": ("head", ZIT, U(8, "z", None) + T(8, "z", None))}


LEVELS = tmp / "levels.json"
def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def edit(c, x, name, pic, side, text, steps, seed, strength, upscale, levels):
    from PIL import Image, ImageOps
    b = io.BytesIO(); ImageOps.fit(Image.open(H / f"{pic}.jpg").convert("RGB"), (side, side), Image.LANCZOS).save(b, "PNG"); (O / f"photo_{pic}_{side}.png").write_bytes(b.getvalue()); LEVELS.write_text(json.dumps(levels or []))
    k = {"name": name, "steps": steps, "strength": strength, "levels": levels}; x["edits"].append(k); on = [True]; seen = []
    def watch():
        last = None
        while on[0]:
            try:
                q = c.images_generate_progress(); now = (q.get("phase"), q.get("step"))
                if q.get("active") and now != last: last = now; seen.append([round(time.time() - t, 2), *now])
            except Exception: pass
            time.sleep(0.2)
    f = dict(init_image = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), steps = steps, seed = seed, strength = strength, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False)
    f.update(dict(upscale = upscale) if upscale else dict(width = side, height = side))
    t = time.time(); w = threading.Thread(target = watch, daemon = True); w.start()
    try:
        g = c.images_generate(text, timeout = 3000, **f)["images"][0]; k["s"] = round(time.time() - t, 1); d = c.images_file(g["id"]); im = Image.open(io.BytesIO(d)).convert("RGB")
        k.update(size = im.size, recorded = [g.get("width"), g.get("height")], px = hashlib.sha256(im.tobytes()).hexdigest()[:16]); (O / f"{x['tree']}_{name}.png").write_bytes(d)
    except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:900]
    on[0] = False; w.join(5); k["progress"] = seen; s = [q for q in seen if q[2]]
    if len(s) > 1 and s[-1][2] > s[0][2]: k["s_per_step"] = round((s[-1][0] - s[0][0]) / (s[-1][2] - s[0][2]), 2)
    print(x["tree"], json.dumps({q: v for q, v in k.items() if q != "progress"}), flush = True); save()


def serve(arm):
    from studio_client import StudioClient
    tree, model, edits = ARMS[arm]; x = {"tree": arm, "edits": []}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"; uh = tmp / f"user_{arm}"; (uh / "studio").mkdir(parents = True, exist_ok = True); be = TREE[tree]
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, R35H_SIGMAS = str(LEVELS), HF_ENDPOINT = os.environ.get("R35GH_HUB") or hubpin.start(), PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R35GH_PYDEPS")])]), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"))
    srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
    try:
        c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
        for _ in range(1200):
            if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
            try: c.health(); break
            except Exception: time.sleep(0.25)
        c.login()
        for i in range(3):
            t = time.time()
            try: c.images_load(timeout = 3000, poll = 0.5, **model); break
            except Exception as ex:
                print("load failed", str(getattr(ex, "detail", ex))[:600], flush = True)
                if i == 2 or srv.poll() is not None: raise
                time.sleep(60)
        q = c.images_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: q.get(k) for k in ("engine", "family", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "conditioning")}; print(arm, "LOAD", x["load_s"], json.dumps(x["status"]), flush = True); save()
        for q_ in edits:
            if q_[0] not in (os.environ.get("R35GH_ONLY") or q_[0]).split(","): continue
            if (time.time() - T0) / 60 > a.lim: x["cut"] = q_[0]; print("CUT", q_[0], flush = True); break
            edit(c, x, *q_)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; (O / f"server_{a.plan}_{arm}.log").write_text("\n".join(l[:700] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", arm, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["trees"] = {k: v.exists() for k, v in TREE.items()}; print(json.dumps(r), flush = True)
    for arm in ARMS: serve(arm)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
