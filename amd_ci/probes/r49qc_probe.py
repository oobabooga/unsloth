#!/usr/bin/env python3
"""FLUX.3 klein, the finished change: sizes, seeds, GGUF build and base model. base = main: the sources, FLUX.2 klein 4B Inpaint, then the engine that runs without PyTorch through its server. head = the change on PyTorch, its FP8 and its GGUF build."""
import argparse, base64, gc, hashlib, io, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r49q"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--scenes", default = ""); p.add_argument("--gguf", default = "flux-3-image-klein-Q8_0.gguf"); p.add_argument("--ref", default = "none"); p.add_argument("--short", action = "store_true"); p.add_argument("--limit", type = float, default = 90)
a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r49qc_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r49qc_")); ART = out.parent / f"r49qc_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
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
        os.environ["UNSLOTH_X_REDRAW_REF"] = env or "none"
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
    if a.state == "base":
        b = load("f3", F3); draw(b, "warm", SCENES["sofa"][0])
        for n in ("sofa", "tulips", "road", "lake", "mug", "cake"): create(b, n).save(files / f"{n}.png")
        same(b, Image.open(files / "sofa.png").convert("RGB"))
    else:
        src = {n: Image.open(files / f"{n}.png").convert("RGB") for n in ("sofa", "tulips", "road", "lake", "mug", "cake")}
        b = load("f3", F3); draw(b, "warm", SCENES["sofa"][0]); create(b, "sofa"); same(b, src["sofa"])
        small = lambda n, k: src[n].resize((k, k), Image.LANCZOS)
        ext(b, "cake", small("cake", 512), "ext_from512"); ext(b, "tulips", small("tulips", 768), "ext_from768"); ext(b, "road", src["road"], "ext_right50", 50, dict(left = False)); ext(b, "mug", src["mug"], "ext_top50", 50, dict(left = False, right = False, top = True)); ext(b, "sofa", src["sofa"], "ext")
        lake = src["lake"]; inp(b, "lake", lake, "inp"); inp(b, "lake", lake, "inp_seed12", seed = 12); m = mark(SCENES["lake"][1], lake.size)
        g = b.generate(prompt = SCENES["lake"][2], steps = 16, guidance = float((b.status().get("generation_defaults") or {}).get("guidance") or 0.0), seeds = [11, 12], init_image = b64(lake), mask_image = b64(m), strength = .8)
        for k, im in zip(("inp", "inp_seed12"), g["images"]):
            im = im.convert("RGB"); im.save(ART / f"lake_{k}_batch.png"); one = np.asarray(Image.open(ART / f"lake_{k}.png").convert("RGB")).astype(int); R.setdefault("batch", {})[k] = dict(mean = float(np.abs(np.asarray(im) - one).mean()), images = len(g["images"]))
        SCENES["lake"] = (SCENES["lake"][0], ("ellipse", .44, .66, .56, .73), SCENES["lake"][2]); inp(b, "lake", lake, "small"); inp(b, "lake", lake, "small_onlymasked", inpaint_only_masked = True); inp(b, "lake", lake, "small_blur", mask_blur = 8)
        draw(b, "sofa_ups2048", SCENES["sofa"][0], init_image = b64(src["sofa"]), upscale = 2.0, strength = .35)
        b.unload(); del b; gc.collect(); torch.cuda.empty_cache()
        b = load("gguf", "unsloth/flux-3-image-klein-GGUF", gguf_filename = a.gguf, transformer_quant = "none"); inp(b, "sofa", src["sofa"], "inp_gguf"); ext(b, "sofa", src["sofa"], "ext_gguf"); ext(b, "tulips", src["tulips"], "ext_gguf")
        b.unload(); del b; gc.collect(); torch.cuda.empty_cache()
        b = load("base", F3 + "-base"); create(b, "sofa", "src_basemodel"); inp(b, "sofa", src["sofa"], "inp_basemodel", negative_prompt = "pillow"); ext(b, "sofa", src["sofa"], "ext_basemodel"); draw(b, "sofa_ups_basemodel", SCENES["sofa"][0], init_image = b64(small("sofa", 512)), upscale = 2.0, strength = .35)
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
