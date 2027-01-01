#!/usr/bin/env python3
"""FLUX.3 klein: Transform, Inpaint, Extend and Upscale on the loaded PyTorch pipeline. base = main: the same Create / Edit pictures, and FLUX.2 klein 4B Inpaint beside it. head = the change."""
import argparse, base64, gc, hashlib, io, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r49q"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--scenes", default = ""); p.add_argument("--short", action = "store_true"); p.add_argument("--limit", type = float, default = 90)
a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r49q_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r49q_")); ART = out.parent / f"r49q_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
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
                src, m = (np.asarray(q) for q in keep); far = np.asarray(Image.fromarray(m).filter(__import__("PIL.ImageFilter", fromlist = ["x"]).MaxFilter(101))) == 0
                if src.shape == px.shape: x["outside_changed"] = int((np.abs(px[far].astype(int) - src[far]).max(-1) > 0).sum()) if far.any() else None; x["inside_mean"] = round(float(np.abs(px[m > 0].astype(int) - src[m > 0]).mean()), 1)
            im.save(ART / f"{key}.jpg", quality = 93); print(key, json.dumps(x), mins(), flush = True); save(); return im
        except Exception: R["errors"][key] = traceback.format_exc()[-1800:]; print(key, R["errors"][key], flush = True); save(); return None
    b = load("f3", F3); src = {}
    for n in names:
        src[n] = draw(b, f"{n}_src", SCENES[n][0]); src[n] and src[n].save(ART / f"{n}_src.png")
    for n in names[:2]:
        draw(b, f"{n}_edit", "Make it night", init_image = b64(src[n]), workflow = "edit"); draw(b, f"{n}_reference", "The same place in winter", init_image = b64(src[n]), workflow = "reference")
    draw(b, f"{names[0]}_src_again", SCENES[names[0]][0])
    if a.state == "base":
        b.unload(); del b; gc.collect(); torch.cuda.empty_cache()
        b = load("f2", F2)
        for n in names: m = mark(SCENES[n][1], src[n].size); draw(b, f"{n}_inp_f2", SCENES[n][2], init_image = b64(src[n]), mask_image = b64(m), strength = .8, keep = (src[n], m))
    else:
        for n in names:
            m = mark(SCENES[n][1], src[n].size)
            for v in ("none", "full", "hole"): draw(b, f"{n}_inp_{v}", SCENES[n][2], v, init_image = b64(src[n]), mask_image = b64(m), strength = .8, keep = (src[n], m))
        for n in names:
            c, m = extend(src[n])
            for v in ("none", "full", "hole"): draw(b, f"{n}_ext_{v}", SCENES[n][0], v, init_image = b64(c), mask_image = b64(m), strength = 1.0, extending = True, keep = (c, m))
        for n in names[: 2 if a.short else 4]:
            for v in ("none", "full"):
                draw(b, f"{n}_tra60_{v}", SCENES[n][0].replace("photo", "watercolor painting"), v, init_image = b64(src[n]), strength = .6)
                draw(b, f"{n}_ups_{v}", SCENES[n][0], v, init_image = b64(src[n].resize((512, 512), Image.LANCZOS)), upscale = 2.0, strength = .35)
        n = names[0]; m = mark(SCENES[n][1], src[n].size)
        draw(b, f"{n}_inp_full_1.0", SCENES[n][2], "full", init_image = b64(src[n]), mask_image = b64(m), strength = 1.0, keep = (src[n], m))
        draw(b, f"{n}_onlymasked_none", SCENES[n][2], "none", init_image = b64(src[n]), mask_image = b64(m), strength = .8, inpaint_only_masked = True, keep = (src[n], m))
        draw(b, f"{names[0]}_src_last", SCENES[names[0]][0])
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
