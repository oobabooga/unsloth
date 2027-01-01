#!/usr/bin/env python3
"""FLUX.2 klein: a marked area plus a reference picture. base = main: sources, Create, Inpaint alone, Edit with two pictures; head = the same and mark + reference."""
import argparse, base64, gc, hashlib, io, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r48e"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--scenes", default = ""); p.add_argument("--arms", default = "grey:say,inner:say,ring:say,grey:plain,grey:plain_tell"); p.add_argument("--seed", type = int, default = 11); p.add_argument("--limit", type = float, default = 90)
a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r48e_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r48e_")); ART = out.parent / f"r48e_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), HF_HOME = str(shared / "hf"), HF_HUB_CACHE = str(shared / "hf/hub"), HF_XET_CACHE = str(shared / "hf/xet"), HF_ASSETS_CACHE = str(shared / "hf/assets"))
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
from scenes import S, SAY, drawn, mark
names = [n for n in (a.scenes.split(",") if a.scenes else S) if n in S]
SIDE = int(os.environ.get("R48E_SIDE") or 1024); F2 = os.environ.get("R48E_MODEL") or "black-forest-labs/FLUX.2-klein-4B"
try:
    import torch, unsloth, diffusers, numpy as np
    from PIL import Image
    from core.inference import diffusion as d
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"); R["module"] = d.__file__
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
        os.environ["UNSLOTH_X_REF"] = env or "src"
        try:
            g = b.status().get("generation_defaults") or {}; base = dict(steps = int(g.get("steps") or 4), guidance = float(g.get("guidance") or 0.0), seed = 11, width = SIDE, height = SIDE); base.update(kw)
            torch.cuda.is_available() and torch.cuda.reset_peak_memory_stats(); t = time.time(); im = b.generate(prompt = prompt, **base)["images"][0].convert("RGB"); sec = round(time.time() - t, 2); px = np.asarray(im)
            x = R["pictures"][key] = dict(s = sec, size = im.size, sha = hashlib.sha256(px.tobytes()).hexdigest()[:16], peak_gib = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0, std = round(float(px.std()), 1))
            if keep is not None:
                src, m = (np.asarray(q) for q in keep); far = np.asarray(Image.fromarray(m).filter(__import__("PIL.ImageFilter", fromlist = ["x"]).MaxFilter(273))) == 0
                if src.shape == px.shape: x["outside_changed"] = int((np.abs(px[far].astype(int) - src[far]).max(-1) > 0).sum()) if far.any() else None; x["inside_mean"] = round(float(np.abs(px[m > 0].astype(int) - src[m > 0]).mean()), 1)
            im.save(ART / f"{key}.png"); print(key, json.dumps(x), mins(), flush = True); save(); return im
        except Exception: R["errors"][key] = traceback.format_exc()[-1800:]; print(key, R["errors"][key], flush = True); save(); return None
    files = shared / "src"; files.mkdir(exist_ok = True); kit = H / "pics"
    b = load("klein4b", F2); src, ref = {}, {}
    draw(b, "warm", "A lighthouse on a rocky coast, photo")
    for n in names:
        s = S[n]
        for k, d1, prompt in (("src", src, s[0]), ("ref", ref, s[2])):
            f = next((q for q in (kit / f"{n.split('-')[0]}_{k}.png", files / f"{n.split('-')[0]}_{k}.png") if q.is_file()), None)
            d1[n] = Image.open(f).convert("RGB") if f else drawn(n.split('-')[0]) if prompt is None else draw(b, f"{n}_{k}", prompt, seed = a.seed)
            d1[n].save(files / f"{n}_{k}.png"); d1[n].save(ART / f"{n}_{k}.png")
    for n in names:
        s = S[n]; m = mark(s[1], src[n].size); I = dict(init_image = b64(src[n])); M = dict(mask_image = b64(m), keep = (src[n], m)); two = dict(reference_images = [b64(ref[n])])
        draw(b, f"{n}_inpaint", s[3], **I, **M, strength = .8)
        draw(b, f"{n}_edit2", s[3] + ", in image 1", workflow = "edit" if "edit" in (b.status().get("workflows") or []) else "reference", **I, **two)
        if a.state == "head":
            for arm in a.arms.split(","):
                how, st = arm.split(":"); text = SAY[n.split("-")[0]] if "plain" in st else s[3]
                if "say" in st: text += ", complete and inside the grey area of image 1"
                if "tell" in st: text += ". Draw what image 2 shows, complete and inside the grey area of image 1."
                draw(b, f"{n}_{how}_{st}", text, env = how, strength = 1.0, **I, **M, **two)
    for n in names[:1]: draw(b, f"{n}_inpaint_again", S[n][3], init_image = b64(src[n]), mask_image = b64(mark(S[n][1], src[n].size)), strength = .8)
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
