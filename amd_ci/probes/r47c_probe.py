#!/usr/bin/env python3
"""Inpaint and Extend on the real server and the native engine: the same requests to main and to the change."""
import argparse, base64, io, json, os, secrets, shutil, signal, socket, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r47c"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--jobs", default = "sky,car,extend"); p.add_argument("--models", default = "zimage"); p.add_argument("--arms", default = "main:11,change:11"); p.add_argument("--limit", type = float, default = 60)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "runs": []}; mins = lambda: (time.time() - T0) / 60
tmp = Path(os.environ.get("RUNNER_TEMP") or "/tmp") / "r47c"; home = tmp / "home"; home.mkdir(parents = True, exist_ok = True); pw = "r47c-" + secrets.token_hex(8); fresh = [True]
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", PYTHONUNBUFFERED = "1", PYTHONUTF8 = "1", UNSLOTH_DISABLE_AUTO_UPDATES = "1", UNSLOTH_STUDIO_HOME = str(home))
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8"); save()
MODELS = {"zimage": (dict(model_path = "unsloth/Z-Image-Turbo-GGUF", gguf_filename = "z-image-turbo-Q4_K_M.gguf"), dict(steps = 9, guidance = 0.0)), "klein": (dict(model_path = "unsloth/FLUX.2-klein-4B-GGUF", gguf_filename = "flux-2-klein-4b-Q4_K_M.gguf"), dict(steps = 4, guidance = 1.0))}
ROAD = "a coastal road with a red vintage sports car, rocky cliffs and the sea behind, evening light, photograph"
JOBS = {"sky": ("photo", "photo_sky_mask", None, 0.8, "a colorful hot air balloon in a clear evening sky, photograph"), "car": ("photo", "photo_car_mask", None, 0.8, "an empty coastal road, asphalt, evening light, photograph"), "half": ("photo", "photo_half_mask", None, 0.8, ROAD), "extend": ("photo_extend", "photo_extend_mask", "outpaint", 1.0, ROAD)}
url = lambda n: "data:image/png;base64," + base64.b64encode((H / "in" / f"{n}.png").read_bytes()).decode()


def measure(raw, src, mask, wf):
    from PIL import Image, ImageChops, ImageFilter
    im = Image.open(io.BytesIO(raw)).convert("RGB"); s = Image.open(H / "in" / f"{src}.png").convert("RGB"); m = Image.open(H / "in" / f"{mask}.png").convert("L").point(lambda v: 255 if v else 0); v = {"size": list(im.size), "own_size": im.size == s.size}
    if im.size != s.size: s, m = s.resize(im.size, Image.LANCZOS), m.resize(im.size, Image.NEAREST)
    b = ImageChops.difference(im, s).split(); d = ImageChops.lighter(ImageChops.lighter(b[0], b[1]), b[2]).point(lambda x: 255 if x else 0); wide = m if wf else m.filter(ImageFilter.MaxFilter(55)); n = lambda x: x.histogram()[255]
    v["far_changed"] = n(ImageChops.darker(d, ImageChops.invert(wide))); v["ring_changed"] = n(ImageChops.darker(d, ImageChops.subtract(wide, m))); return v


def end(srv):
    for s in (signal.SIGTERM, signal.SIGKILL):
        try: os.killpg(srv.pid, s); srv.wait(60); return
        except Exception: pass


def serve(arm, be, seeds):
    from studio_client import StudioClient
    x = {"arm": arm, "at_min": round(mins(), 1), "pics": {}, "load": {}}; r["runs"].append(x); lp = tmp / f"server_{arm}.log"
    try:
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        e = dict(env, PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be)]), **({"UNSLOTH_STUDIO_PASSWORD": pw} if fresh[0] else {})); fresh[0] = False
        srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = e, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(8)
            for name in a.models.split(","):
                spec, f = MODELS[name]; c.images_load(**spec, timeout = 5400, poll = 0.5); s = c.images_status(); x["load"][name] = {k: s.get(k) for k in ("engine", "device", "gguf_filename", "workflows")}; print(arm, x["load"], flush = True)
                for job, seed in [(j, n) for n in seeds for j in a.jobs.split(",")]:
                    src, mask, wf, strength, prompt = JOBS[job]; v = x["pics"][f"{name}_{job}_{seed}"] = {}; t = time.time()
                    try:
                        if mins() > a.limit: raise RuntimeError("time limit")
                        g = c.images_generate(prompt, timeout = 3000, seed = seed, width = 1024, height = 1024, init_image = url(src), mask_image = url(mask), workflow = wf, strength = strength, **f)["images"][0]; raw = c.images_file(g["id"]); v["s"] = round(time.time() - t, 1); out.with_name(f"{arm}_{name}_{job}_{seed}.png").write_bytes(raw); v.update(measure(raw, src, mask, wf))
                    except Exception as ex: v["error"] = str(getattr(ex, "detail", ex))[:700]
                    print(arm, name, job, seed, v, flush = True); save()
        finally: end(srv)
    except Exception as ex: x["error"] = str(getattr(ex, "detail", ex))[:700]
    finally: L = [l for l in (lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if lp.exists() else []) if "assword" not in l and pw not in l]; x["log_tail"] = [l[:300] for l in L][-60:]; save(); print(arm, x.get("error"), flush = True); time.sleep(4)


try:
    if a.state == "head":
        head = Path(os.path.abspath(a.checkout)) / "studio" / "backend"; base = head.parents[1].parent / "base" / "studio" / "backend"; trees = [("def keep_outside_mask" in (d / "core/inference/diffusion_mask.py").read_text(encoding = "utf-8")) for d in (base, head)]
        if trees != [False, True]: raise RuntimeError(f"wrong trees {trees}")
        for n in a.models.split(","):
            s = MODELS[n][0]; q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", s["model_path"], "--allow", s["gguf_filename"], "--limit-min", "40"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); print("fetch", n, q.returncode, (q.stdout + q.stderr)[-300:], flush = True)
        raw = tmp / "raw"; shutil.copytree(base.parents[1], raw, ignore = shutil.ignore_patterns(".git", "node_modules"), symlinks = True); f = raw / "studio/backend/core/inference/sd_cpp_backend.py"; t = f.read_text(encoding = "utf-8"); paste = "return overlay_with_mask(image, self.source, blur_mask(self.mask, self.mask_blur))"
        if t.count(paste) != 1: raise RuntimeError("no paste found")
        f.write_text(t.replace(paste, "return image"), encoding = "utf-8")  # what the engine drew, nothing put back
        for q in a.arms.split(","): arm, seeds = q.split(":"); serve(arm, {"main": base, "change": head, "raw": raw / "studio" / "backend"}[arm], [int(n) for n in seeds.split("+")])
except Exception as e: r["error"] = repr(e)[:800]
r["min"] = round(mins(), 1); r["done"] = True; save(); print("done", r["min"], "min", r.get("error"))
