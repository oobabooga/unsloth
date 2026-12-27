#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: pictures from photos on the native engine, main against the change, one server per model and tree."""
import argparse, base64, hashlib, io, json, os, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r35h2"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 75)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R35H2_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r35h2"; tmp.mkdir(parents = True, exist_ok = True); pw = "r35h2-" + secrets.token_hex(8); O = out.parent / "r35h2"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; TREE = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
F3 = dict(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = "flux-3-image-klein-Q4_K_M.gguf", engine = "sd_cpp")
ZIT = dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q4_K_M.gguf", engine = "sd_cpp")
WORDS = {"menu": 'A photo of a printed menu card standing on a wooden cafe table. Large title "MENU", below it smaller printed lines: "Tomato soup 4.50", "Grilled cheese 6.00", "Apple pie 3.80", "Green tea 2.20", and tiny text at the bottom "Open daily from 8 to 17"',
         "vase": "A studio photo of a plain white ceramic vase on a white table in front of an empty pale blue wall, soft even light, large flat areas",
         "face": "A close portrait photo of an elderly man with grey beard stubble, wrinkles and freckles, wearing a dark wool sweater, window light, plain background",
         "bridge": "A photo of an old stone arch bridge over a stream with rocks, surrounded by autumn trees with yellow leaves",
         "fox": "A photo of a red fox sitting in the snow in front of a wooden cabin with a lit window at dusk"}
TR = "A photo of a red fox wearing a red knitted scarf around its neck, sitting in the snow in front of a wooden cabin with a lit window at dusk"
# a case: name, photo (None = draw one), side of the photo, prompt, steps, seed, strength, enlarge by
MAIN8 = [(f"{p_}_s{k}", p_, 1024, WORDS[p_], 16, k, 0.35, 2.0) for p_ in ("menu", "vase", "face", "bridge") for k in (21, 22)]
SAME = [("same_up100", "fox", 512, WORDS["fox"], 16, 11, 1.0, 2.0), ("same_tr60", "fox", 1024, TR, 16, 11, 0.6, None)]
FEW = [(f"few{n}", "fox", 1024, WORDS["fox"], n, 11, 0.6, 2.0) for n in (4, 8)]
SLIDE = [(f"slide{int(s_ * 100)}", "fox", 1024, WORDS["fox"], 16, 11, s_, 2.0) for s_ in (0.15, 0.25, 0.35, 0.5, 0.75)]
ARMS = {"draw": ("base", ZIT, [(p_, None, 1024, WORDS[p_], 8, 5, None, None) for p_ in ("menu", "vase", "face")]), "base": ("base", F3, MAIN8 + SAME + FEW), "head": ("head", F3, MAIN8 + SLIDE + SAME + FEW)}


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def edit(c, x, name, pic, side, text, steps, seed, strength, upscale):
    from PIL import Image, ImageOps
    b = io.BytesIO()
    if pic:
        made = O / f"draw_{pic}.png"; ImageOps.fit(Image.open(made if made.exists() else H / f"{pic}.jpg").convert("RGB"), (side, side), Image.LANCZOS).save(b, "PNG"); (O / f"photo_{pic}_{side}.png").write_bytes(b.getvalue())
    k = {"name": name, "steps": steps, "strength": strength}; x["edits"].append(k); on = [True]; seen = []
    def watch():
        last = None
        while on[0]:
            try:
                q = c.images_generate_progress(); now = (q.get("phase"), q.get("step"))
                if q.get("active") and now != last: last = now; seen.append([round(time.time() - t, 2), *now])
            except Exception: pass
            time.sleep(0.2)
    f = dict(steps = steps, seed = seed, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False)
    if pic: f.update(init_image = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(), strength = strength)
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
    e = dict(env, HF_ENDPOINT = os.environ.get("R35H2_HUB") or hubpin.start(), PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R35H2_PYDEPS")])]), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"))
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
            if q_[0] not in (os.environ.get("R35H2_ONLY") or q_[0]).split(","): continue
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
