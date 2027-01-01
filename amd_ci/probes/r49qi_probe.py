#!/usr/bin/env python3
"""FLUX.3 klein, the finished change: sizes, seeds, GGUF build and base model. base = main: the sources, FLUX.2 klein 4B Inpaint, then the engine that runs without PyTorch through its server. head = the change on PyTorch, its FP8 and its GGUF build."""
import argparse, base64, gc, hashlib, io, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r49q"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--scenes", default = ""); p.add_argument("--gguf", default = "flux-3-image-klein-Q8_0.gguf"); p.add_argument("--ref", default = "none"); p.add_argument("--part", default = "four"); p.add_argument("--short", action = "store_true"); p.add_argument("--limit", type = float, default = 90)
a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r49qi_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r49qi_")); ART = out.parent / f"r49qi_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), HF_HOME = str(shared / "hf"), HF_HUB_CACHE = str(shared / "hf/hub"), HF_XET_CACHE = str(shared / "hf/xet"), HF_ASSETS_CACHE = str(shared / "hf/assets"))
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
from scenes import SCENES, mark, extend
names = [n for n in (a.scenes.split(",") if a.scenes else SCENES) if n in SCENES]
F3, F2 = "black-forest-labs/flux-3-image-klein", "black-forest-labs/FLUX.2-klein-4B"
try:
    import torch, unsloth, diffusers, numpy as np
    from PIL import Image
    from core.inference import diffusion as d
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__
    if str(Path(a.checkout).resolve()) not in str(Path(d.__file__).resolve()): raise RuntimeError(f"wrong tree {d.__file__}")
    def b64(im): q = io.BytesIO(); im.save(q, "PNG", compress_level = 1); return base64.b64encode(q.getvalue()).decode()
    def load(name, repo, **extra):
        b = d.DiffusionBackend(); t = time.time(); b.begin_load(repo, **extra)
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
            if time.time() - t > 2700: raise TimeoutError(str(b.status())[:800])
            time.sleep(0.5)
        s = b.status(); R["loads"][name] = dict(s = round(time.time() - t, 1), **{k: s.get(k) for k in ("family", "dtype", "transformer_quant", "offload_policy", "workflows", "supports_inpaint_only_masked", "generation_defaults", "speed_optims")}); print("LOAD", name, json.dumps(R["loads"][name], default = str), flush = True); save(); return b
    def draw(b, key, prompt, env = None, keep = None, **kw):
        if mins() > a.limit: R["errors"][key] = f"no time left at {mins()} min"; return None
        os.environ["UNSLOTH_X_EXT"] = env or "stretch:0"
        try:
            g = b.status().get("generation_defaults") or {}; base = dict(steps = int(g.get("steps") or 16), guidance = float(g.get("guidance") or 0.0), seed = 11, width = 1024, height = 1024); base.update(kw)
            torch.cuda.reset_peak_memory_stats(); t = time.time(); im = b.generate(prompt = prompt, **base)["images"][0].convert("RGB"); sec = round(time.time() - t, 2); px = np.asarray(im)
            x = R["pictures"][key] = dict(s = sec, size = im.size, sha = hashlib.sha256(px.tobytes()).hexdigest()[:16], peak_gib = round(torch.cuda.max_memory_allocated() / 2**30, 2), std = round(float(px.std()), 1))
            if keep is not None:
                src, m = (np.asarray(q) for q in keep); far = np.asarray(Image.fromarray(m).filter(__import__("PIL.ImageFilter", fromlist = ["x"]).MaxFilter(273))) == 0
                if src.shape == px.shape: x["outside_changed"] = int((np.abs(px[far].astype(int) - src[far]).max(-1) > 0).sum()) if far.any() else None; x["inside_mean"] = round(float(np.abs(px[m > 0].astype(int) - src[m > 0]).mean()), 1)
            im.save(ART / f"{key}.png"); print(key, json.dumps(x), mins(), flush = True); save(); return im
        except Exception: R["errors"][key] = traceback.format_exc()[-1800:]; print(key, R["errors"][key], flush = True); save(); return None
    files = shared / "src"; files.mkdir(exist_ok = True)
    def create(b, n, tag = "src", **kw): return draw(b, f"{n}_{tag}", SCENES[n][0], **kw)
    def inp(b, n, im, tag, **kw): m = mark(SCENES[n][1], im.size); return draw(b, f"{n}_{tag}", SCENES[n][2], keep = (im, m), init_image = b64(im), mask_image = b64(m), strength = .8, **kw)
    def ext(b, n, im, tag, pct = 25, sides = {}, **kw): c, m = extend(im, pct, **sides); return draw(b, f"{n}_{tag}", SCENES[n][0], keep = (c, m), init_image = b64(c), mask_image = b64(m), strength = 1.0, extending = True, **kw)
    def same(b, im):
        draw(b, "sofa_edit", "Make the sofa dark blue", init_image = b64(im), workflow = "edit"); draw(b, "sofa_reference", "The same sofa on a beach", init_image = b64(im), workflow = "reference")
    N = ("car", "sign", "cake", "mug", "tulips", "sofa", "road", "lake"); F = dict(top = True, bottom = True); TOP = dict(left = False, right = False, top = True)
    NEW = dict(car = "Trees and a wooden fence", sign = "More bricks", cake = "A fork and a napkin on the table", sofa = "A floor lamp and a green plant", mug = "Kitchen shelves", tulips = "A curtain", road = "A farm house and trees", lake = "More trees on the shore")
    def words(n, text, f): old = SCENES[n]; SCENES[n] = (text, *old[1:]); f(); SCENES[n] = old
    F = dict(top = True, bottom = True)
    def wide(n, im):
        for tag, sides in {"four": (("four", F),), "lr": (("lr", {}),)}[a.part]: c, m = extend(im, 25, **sides); yield f"{n}_{tag}_new", NEW[n], dict(init_image = b64(c), mask_image = b64(m), strength = 1.0, extending = True), (c, m)
    def native(src):
        import secrets, signal, socket, subprocess
        from studio_client import StudioClient
        pw = "r49q-" + secrets.token_hex(8); home = W / "home_native"; home.mkdir(); be = Path(a.checkout).resolve() / "studio" / "backend"; lp = W / "server.log"
        env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
        env.update(UNSLOTH_STUDIO_HOME = str(home), UNSLOTH_STUDIO_PASSWORD = pw, UNSLOTH_DISABLE_AUTO_UPDATES = "1", PYTHONUNBUFFERED = "1", PYTHONPATH = os.pathsep.join([str(H / "notorch"), str(be)]))
        with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
        srv = subprocess.Popen([sys.executable, "run.py", "--api-only", "--host", "127.0.0.1", "--port", str(port)], cwd = be, env = env, stdout = open(lp, "w", encoding = "utf-8"), stderr = subprocess.STDOUT, start_new_session = True)
        try:
            c = StudioClient(f"http://127.0.0.1:{port}", username = "unsloth", password = pw, timeout = 3000)
            for _ in range(400):
                if srv.poll() is not None: raise RuntimeError(f"server exited {srv.returncode}")
                try: c.health(); break
                except Exception: time.sleep(1)
            c.login(); time.sleep(8); t = time.time(); c.images_load(model_path = "unsloth/flux-3-image-klein-GGUF", gguf_filename = a.gguf, timeout = 5400, poll = 1); s = c.images_status()
            R["loads"]["native"] = {**{q: s.get(q) for q in ("engine", "device", "gguf_filename", "workflows")}, "s": round(time.time() - t, 1)}; print("LOAD native", R["loads"]["native"], flush = True)
            for n in names:
                for k, prompt, f, keep in wide(n, src[n]):
                    if mins() > a.limit: R["errors"][k] = "no time left"; continue
                    f = dict(f); ext = f.pop("extending", None)
                    if ext: f["workflow"] = "outpaint"
                    try:
                        t = time.time(); g = c.images_generate(prompt, timeout = 3000, seed = 11, width = 1024, height = 1024, steps = 16, guidance = 0.0, **f)["images"][0]; sec = round(time.time() - t, 2)
                        note(k + "_native", Image.open(io.BytesIO(c.images_file(g["id"]))).convert("RGB"), sec, keep)
                    except Exception as e: R["errors"][k] = str(getattr(e, "detail", e))[:700]; print(k, R["errors"][k], flush = True); save()
        finally:
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try: os.killpg(srv.pid, sig); srv.wait(60); break
                except Exception: pass
            L = [l for l in lp.read_text(encoding = "utf-8", errors = "replace").splitlines() if "assword" not in l and pw not in l]; R["log"] = [l[:260] for l in L if any(w in l.lower() for w in ("engine", "sd_cpp", "error"))][-60:]
    def note(key, im, sec, keep):
        px = np.asarray(im); x = R["pictures"][key] = dict(s = sec, size = im.size, sha = hashlib.sha256(px.tobytes()).hexdigest()[:16], peak_gib = "-", std = round(float(px.std()), 1))
        if keep is not None:
            s0, m = (np.asarray(q) for q in keep); far = np.asarray(Image.fromarray(m).filter(__import__("PIL.ImageFilter", fromlist = ["x"]).MaxFilter(273))) == 0
            if s0.shape == px.shape: x["outside_changed"] = int((np.abs(px[far].astype(int) - s0[far]).max(-1) > 0).sum()) if far.any() else None
        im.save(ART / f"{key}.png"); print(key, json.dumps(x), mins(), flush = True); save()
    if a.state == "base":
        b = load("f3", F3); src = {}
        for n in N: src[n] = create(b, n); src[n].save(files / f"{n}.png")
        b.unload(); del b; gc.collect(); torch.cuda.empty_cache(); names = list(N); native(src)
    else:
        src = {n: Image.open(files / f"{n}.png").convert("RGB") for n in N}; b = load("f3", F3); create(b, "car")
        if a.part == "four":
            for n, t in NEW.items(): words(n, t, lambda: ext(b, n, src[n], "lr_new"))
        else:
          for n, t in (("car", "Extend the picture"), ("car", "More"), ("sign", "Extend the picture"), ("cake", "Extend the picture"), ("lake", "Wider view")): words(n, t, lambda: ext(b, n, src[n], "four_" + t.split()[0].lower(), 25, F))
    for f in sorted(ART.glob("*_four_*.png")) + sorted(ART.glob("*_lr_*.png")):   # a copy in the log, should the upload fail
        im = Image.open(f).convert("RGB"); im.thumbnail((420, 420)); q = io.BytesIO(); im.save(q, "JPEG", quality = 70); t = base64.b64encode(q.getvalue()).decode()
        for k in range(0, len(t), 900): print("PIC", f.stem, k // 900, t[k:k + 900], flush = True)
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
