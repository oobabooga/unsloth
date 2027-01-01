#!/usr/bin/env python3
"""FLUX.3 klein, the finished change: sizes, seeds, GGUF build and base model. base = main: the sources, FLUX.2 klein 4B Inpaint, then the engine that runs without PyTorch through its server. head = the change on PyTorch, its FP8 and its GGUF build."""
import argparse, base64, gc, hashlib, io, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r49q"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--scenes", default = ""); p.add_argument("--gguf", default = "flux-3-image-klein-Q8_0.gguf"); p.add_argument("--ref", default = "none"); p.add_argument("--short", action = "store_true"); p.add_argument("--limit", type = float, default = 90)
a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r49qg_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r49qg_")); ART = out.parent / f"r49qg_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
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
    NEW = dict(car = "Trees and a wooden fence", sign = "More bricks", cake = "A fork and a napkin on the table", sofa = "A floor lamp and a green plant")
    def words(n, text, f): old = SCENES[n]; SCENES[n] = (text, *old[1:]); f(); SCENES[n] = old
    if a.state == "base":
        b = load("f3", F3)
        for n in N: create(b, n).save(files / f"{n}.png")
    else:
        src = {n: Image.open(files / f"{n}.png").convert("RGB") for n in N}; b = load("f3", F3); create(b, "car"); small = lambda n, k: src[n].resize((k, k), Image.LANCZOS)
        if a.ref == "sides":
            for n in ("tulips", "cake", "sofa", "road", "mug", "lake"): ext(b, n, src[n], "four", 25, F)
            for n in N: ext(b, n, src[n], "lr")
            ext(b, "road", src["road"], "four10", 10, F); ext(b, "car", src["car"], "lr50", 50)
        else:
            for n, t in NEW.items(): words(n, t, lambda: ext(b, n, src[n], "four_new", 25, F))
            words("car", "", lambda: ext(b, "car", src["car"], "four_empty", 25, F)); words("cake", NEW["cake"], lambda: ext(b, "cake", small("cake", 512), "lr512_new"))
            b.unload(); del b; gc.collect(); torch.cuda.empty_cache()
            b = load("gguf", "unsloth/flux-3-image-klein-GGUF", gguf_filename = a.gguf, transformer_quant = "none"); ext(b, "car", src["car"], "four_gguf", 25, F); ext(b, "cake", small("cake", 512), "lr512_gguf")
            b.unload(); del b; gc.collect(); torch.cuda.empty_cache()
            b = load("base", F3 + "-base"); ext(b, "cake", small("cake", 512), "lr512_basemodel"); ext(b, "sign", small("sign", 768), "four768_basemodel", 25, F)
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
