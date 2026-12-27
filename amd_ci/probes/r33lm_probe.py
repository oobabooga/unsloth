#!/usr/bin/env python3
"""Radeon 8060S (Linux) over Studio's HTTP routes: the same edits on the merge base and on the change, same seeds, one server per tree. --plan qwen or flux."""
import argparse, base64, hashlib, io, json, os, secrets, shutil, signal, socket, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r33lm"; sys.path.insert(0, str(H)); import hubpin
p = argparse.ArgumentParser(); p.add_argument("--state", default = "head"); p.add_argument("--checkout"); p.add_argument("--out", default = "out/obs_head.json"); p.add_argument("--plan"); p.add_argument("--lim", type = float, default = 75)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); out.parent.mkdir(parents = True, exist_ok = True); T0 = time.time(); r = {"state": a.state, "plan": a.plan, "runs": []}; save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
if a.state != "head": sys.exit(0)
tmp = Path(os.environ.get("R33_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r33lm"; tmp.mkdir(parents = True, exist_ok = True); pw = "r33-" + secrets.token_hex(8); O = out.parent / "r33lm"; O.mkdir(exist_ok = True)
head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; TREE = {"head": head, "base": head.parents[1].parent / "base" / "studio" / "backend"}
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1")
KEEP = " Keep everything else exactly the same."
MODEL = {"qwen": dict(model_path = "unsloth/Qwen-Image-Edit-2511-GGUF", gguf_filename = "qwen-image-edit-2511-Q4_K_M.gguf", engine = "diffusers"), "flux": dict(model_path = "black-forest-labs/flux-3-image-klein", transformer_quant = "int8", engine = "diffusers")}
MODEL.update(json.loads(os.environ.get("R33_MODELS") or "{}"))
# (name, picture, instruction, seed, steps on main, steps with the change, extra fields with the change)
Q = [("bridge", "bridge", "Add a small red kayak on the stream below the bridge." + KEEP, 11, 8, 8, {}), ("sofa", "sofa", "Change the green sofa to dark blue velvet." + KEEP, 12, 8, 8, {}), ("bike", "bike", "Change the red bicycle to bright yellow." + KEEP, 13, 8, 8, {}),
     ("bridge_named", "bridge", "Add a small red kayak on the stream below the bridge." + KEEP, 11, 0, 8, dict(width = 1920, height = 1088)), ("street", "street", "Paint the pale yellow house light green." + KEEP, 14, 2, 8, {})]
F = [("street", "street", "Make the white car red." + KEEP, 21, 16, 16, {}), ("road", "road", "Add a brown dog sitting in the middle of the road." + KEEP, 22, 16, 16, {}), ("door", "door", "Change the red bicycle to bright yellow." + KEEP, 23, 16, 16, {}),
     ("brick", "brick", "Put a large green potted plant in the arched doorway." + KEEP, 24, 16, 16, {}), ("light", "light", "Add a small sailing boat on the horizon at the left." + KEEP, 25, 16, 16, {}), ("street_again", "street", "Make the white car red." + KEEP, 21, 0, 16, {})]
JOB = {"qwen": (Q, 4.0), "flux": (F, None)}[a.plan]


def stop(srv):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, sig); srv.wait(100); return
        except Exception: pass


def edit(c, x, name, pic, text, seed, steps, extra):
    from PIL import Image
    k = {"name": name, "steps": steps}; x["edits"].append(k); on = [True]; seen = []
    def watch():
        last = None
        while on[0]:
            try:
                q = c.images_generate_progress(); now = (q.get("phase"), q.get("step"))
                if q.get("active") and now != last: last = now; seen.append([round(time.time() - t, 2), *now])
            except Exception: pass
            time.sleep(0.2)
    f = dict(init_image = "data:image/jpeg;base64," + base64.b64encode((H / f"{pic}.jpg").read_bytes()).decode(), workflow = "edit", steps = steps, seed = seed, batch_size = 1, enhance_prompt = False, allow_oversized = True, live_preview = False, **extra)
    if JOB[1] is not None: f["guidance"] = JOB[1]
    t = time.time(); w = threading.Thread(target = watch, daemon = True); w.start()
    try:
        g = c.images_generate(text, timeout = 3000, **f)["images"][0]; k["s"] = round(time.time() - t, 1); d = c.images_file(g["id"]); im = Image.open(io.BytesIO(d)).convert("RGB")
        k.update(size = im.size, recorded = [g.get("width"), g.get("height")], px = hashlib.sha256(im.tobytes()).hexdigest()[:16]); (O / f"{a.plan}_{name}_{x['tree']}.png").write_bytes(d)
    except Exception as ex: k["error"] = str(getattr(ex, "detail", ex))[:900]
    on[0] = False; w.join(5); k["progress"] = seen; s = [q for q in seen if q[2]]
    if len(s) > 1 and s[-1][2] > s[0][2]: k["s_per_step"] = round((s[-1][0] - s[0][0]) / (s[-1][2] - s[0][2]), 2)
    print(x["tree"], json.dumps({q: v for q, v in k.items() if q != "progress"}), flush = True); save()


def serve(tree):
    from studio_client import StudioClient
    x = {"tree": tree, "edits": []}; r["runs"].append(x); lp = tmp / f"server_{tree}.log"; uh = tmp / f"user_{tree}"; (uh / "studio").mkdir(parents = True, exist_ok = True); be = TREE[tree]
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    e = dict(env, HF_ENDPOINT = os.environ.get("R33_HUB") or hubpin.start(), PYTHONPATH = os.pathsep.join([str(be), *filter(None, [os.environ.get("R33_PYDEPS")])]), UNSLOTH_STUDIO_PASSWORD = pw, HOME = str(uh), XDG_CACHE_HOME = str(uh / ".cache"), UNSLOTH_STUDIO_HOME = str(uh / "studio"))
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
            try: c.images_load(timeout = 3000, poll = 0.5, **MODEL[a.plan]); break
            except Exception as ex:
                print("load failed", str(getattr(ex, "detail", ex))[:600], flush = True)
                if i == 2 or srv.poll() is not None: raise
                time.sleep(60)
        q = c.images_status(); x["load_s"] = round(time.time() - t, 1); x["status"] = {k: q.get(k) for k in ("engine", "family", "gguf_filename", "transformer_quant", "text_encoder_quant", "offload_policy", "dtype", "conditioning")}; print(tree, "LOAD", x["load_s"], json.dumps(x["status"]), flush = True); save()
        for name, pic, text, seed, sb, sh, extra in JOB[0]:
            n = sb if tree == "base" else sh
            if not n or name not in (os.environ.get("R33_ONLY") or name).split(","): continue
            if (time.time() - T0) / 60 > a.lim: x["cut"] = name; print("CUT", name, flush = True); break
            edit(c, x, name, pic, text, seed, int(os.environ.get("R33_STEPS") or n), {} if tree == "base" else extra)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:900]
    finally:
        stop(srv); L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; (O / f"server_{a.plan}_{tree}.log").write_text("\n".join(l[:700] for l in L if "/api/health" not in l and 'progress"' not in l), encoding = "utf-8")
        if x.get("error"): print("ERROR", tree, x["error"], *[l[:300] for l in L][-25:], sep = "\n", flush = True)
        save(); time.sleep(3)


try:
    import torch
    r["torch"] = torch.__version__; r["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None; r["disk_free_gb"] = round(shutil.disk_usage(tmp).free / 1e9, 1); r["trees"] = {k: v.exists() for k, v in TREE.items()}; print(json.dumps(r), flush = True)
    for tree in ("head", "base"): serve(tree)
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
