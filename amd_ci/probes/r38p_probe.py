#!/usr/bin/env python3
"""Pictures of single files whose companions come from a sibling model (base and head), and of the models' own folders (head)."""
import argparse, gc, hashlib, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r38p"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r38p_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r38p_")); ART = out.parent / f"r38p_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
R["disk_free_gb"] = round(shutil.disk_usage(shared).free / 1e9); print("free GB", R["disk_free_gb"], flush = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
FOX = "A red fox in fresh snow in front of a small wooden cabin, morning light, photo"
K4 = "black-forest-labs/FLUX.2-klein-base-4B"; RAW = "unsloth/Krea-2-Raw"; XL = "stabilityai/sdxl-turbo"
off = dict(transformer_quant = "off")
# name: repo, load arguments, picture arguments, the folder's name, on which state
CELLS = [
    ("turbo_folder", XL, {}, [dict(steps = 1, guidance = 0.0, size = 512), dict(steps = 4, guidance = 0.0, size = 512)], None, "head"),
    ("turbo_file", XL, dict(model_kind = "single_file", gguf_filename = "sd_xl_turbo_1.0_fp16.safetensors"), [dict(steps = 1, guidance = 0.0, size = 512), dict(steps = 4, guidance = 0.0, size = 512)], "turbo_folder", "both"),
    ("klein_folder", K4, off, [dict(steps = 20, guidance = 5.0, size = 1024)], None, "head"),
    ("klein_file", K4, dict(off, model_kind = "single_file", gguf_filename = "flux-2-klein-base-4b.safetensors"), [dict(steps = 20, guidance = 5.0, size = 1024)], "klein_folder", "both"),
    ("raw_file", RAW, dict(off, model_kind = "single_file", gguf_filename = "raw.safetensors"), [dict(steps = 28, guidance = 3.5, size = 1024)], "raw_folder", "both"),
    ("raw_folder", RAW, off, [dict(steps = 28, guidance = 3.5, size = 1024)], None, "head"),
    ("raw_file_int8", RAW, dict(transformer_quant = "int8", model_kind = "single_file", gguf_filename = "raw.safetensors"), [dict(steps = 28, guidance = 3.5, size = 1024)], "raw_folder", "head"),
]
try:
    import torch, unsloth, diffusers, numpy as np
    from PIL import Image
    from core.inference import diffusion as d
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__
    # A repo with the files of both klein models says on its card: made from klein-4B.
    tag = d._hf_base_model; d._hf_base_model = lambda repo, token = None: "black-forest-labs/FLUX.2-klein-4B" if repo == K4 else tag(repo, token)

    def load(name, repo, extra):
        b = d.DiffusionBackend(); t = time.time(); b.begin_load(repo, **extra)
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
            if time.time() - t > 1500: raise TimeoutError(str(b.status())[:800])
            time.sleep(0.5)
        s = b._state; q = b.status(); c = dict(s.pipe.scheduler.config)
        R["loads"][name] = dict(s = round(time.time() - t, 1), family = s.family.name, base = s.base_repo, quant = s.transformer_quant, dtype = s.dtype, offload = s.offload_policy, is_distilled = s.pipe.config.get("is_distilled"), scheduler = type(s.pipe.scheduler).__name__, spacing = c.get("timestep_spacing"), status = {k: v for k, v in q.items() if "guidance" in k or "step" in k and not isinstance(v, (list, dict))}); print(name, json.dumps(R["loads"][name], default = str), flush = True); save(); return b

    def against(x, y): df = abs(x.astype(int) - y.astype(int)); return {"changed_bytes": int((df > 0).sum()), "of": int(df.size), "mean": round(float(df.mean()), 4), "max": int(df.max())}

    def key(name, args, many): return f"{name}_{args['steps']}" if many else name
    for name, repo, extra, draws, folder, where in CELLS:
        if where == "head" and a.state != "head": continue
        if mins() > (17 if a.state == "base" else 34): R["pictures"][name] = {"error": f"no time left at {mins()} min"}; save(); continue
        try:
            b = load(name, repo, extra)
            for args in draws:
                k = key(name, args, len(draws) > 1); t = time.time(); im = b.generate(prompt = FOX, width = args["size"], height = args["size"], seed = 11, guidance = args["guidance"], steps = args["steps"])["images"][0].convert("RGB")
                px = np.asarray(im); im.save(ART / f"{k}.png"); sig = [round(float(v), 4) for v in b._state.pipe.scheduler.sigmas][:6]
                R["pictures"][k] = dict(s = round(time.time() - t, 1), std = round(float(px.std()), 1), sha = hashlib.sha256(px.tobytes()).hexdigest()[:16], sigmas = sig); print(k, json.dumps(R["pictures"][k]), flush = True); save()
            b.unload(); del b; gc.collect(); torch.cuda.empty_cache()
        except Exception: R["pictures"][name] = {"error": traceback.format_exc()[-1800:]}; print(name, R["pictures"][name]["error"], flush = True); save()
    if a.state == "head":
        R["base_vs_folder"] = {}
        for name, _r, _e, draws, folder, _w in CELLS:
            for args in draws if folder else ():
                k, f = key(name, args, len(draws) > 1), ART / f"{key(folder, args, len(draws) > 1)}.png"; old = out.parent / "r38p_base" / f"{k}.png"
                if not f.is_file(): continue
                ref = np.asarray(Image.open(f))
                if (ART / f"{k}.png").is_file(): R["pictures"][k]["vs_folder"] = against(np.asarray(Image.open(ART / f"{k}.png")), ref)
                if old.is_file(): R["base_vs_folder"][k] = against(np.asarray(Image.open(old)), ref)
        print(json.dumps(R["base_vs_folder"]), json.dumps({k: x.get("vs_folder") for k, x in R["pictures"].items()}), flush = True)
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); save(); sys.stdout.flush(); os._exit(0)
