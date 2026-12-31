#!/usr/bin/env python3
"""Fast SDXL files with the noise steps of main (base) and of the change (head): the same prompts and seeds, the steps and guidance that Studio offers."""
import argparse, base64, gc, hashlib, io, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r48j"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--cells", default = ""); p.add_argument("--limit", type = float, default = 55); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r48j_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r48j_")); ART = out.parent / f"r48j_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
R["disk_free_gb"] = round(shutil.disk_usage(shared).free / 1e9); print("free GB", R["disk_free_gb"], flush = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
P = ["A red fox in fresh snow in front of a small wooden cabin, morning light, photo", "A glass bowl of oranges and green grapes on a blue tablecloth beside a window, photo", "A narrow street in an old town after rain at night, lanterns, wet cobblestones, photo"]
L = "ByteDance/SDXL-Lightning"; RV = "SG161222/RealVisXL_V5.0_Lightning"; DT = "Lykon/dreamshaper-xl-v2-turbo"; B = "stabilityai/stable-diffusion-xl-base-1.0"
one = lambda f: dict(family_override = "sdxl", model_kind = "single_file", gguf_filename = f)
LO = [(L + ":sdxl_lightning_4step_lora.safetensors", 1.0)]
grid = [dict(prompt = i, seed = s) for i in range(3) for s in (11, 12)]
# name: repo, load arguments, pictures (steps and guidance: Studio's own unless named)
CELLS = {
    "light1": (L, one("sdxl_lightning_1step_x0.safetensors"), grid),
    "light2": (L, one("sdxl_lightning_2step.safetensors"), grid),
    "light4": (L, one("sdxl_lightning_4step.safetensors"), grid + [dict(prompt = 0, seed = 11, redraw = 0.35, tag = "redraw35")]),
    "realvis": (RV, one("RealVisXL_V5.0_Lightning_fp16.safetensors"), grid + [dict(prompt = i, seed = 11, guidance = 1.5, tag = "g15") for i in range(3)] + [dict(prompt = i, seed = 11, steps = 5, guidance = 1.5, sampler = "dpmpp_2m_sde", schedule_type = "karras", tag = "card") for i in range(3)]),
    "dreamturbo": (DT, one("DreamShaperXL_Turbo_v2_1.safetensors"), grid + [dict(prompt = i, seed = 11, guidance = 2.0, tag = "g20") for i in range(3)]),
    "base": (B, {}, [dict(prompt = i, seed = 11) for i in range(3)] + [dict(prompt = i, seed = s, steps = 4, guidance = 0.0, loras = [(L + ":sdxl_lightning_4step_lora.safetensors", 1.0)], tag = "lora4") for i in range(3) for s in (11, 12)] + [dict(prompt = 0, seed = 11, tag = "again")]),
    "user": (B, {}, [dict(prompt = i, seed = 11, tag = t, loras = LO, **k) for t, k in (("25steps", dict(steps = 25, guidance = 7.0)), ("cfg7", dict(steps = 4, guidance = 7.0)), ("eulera", dict(steps = 4, guidance = 0.0, sampler = "euler_a")), ("karras", dict(steps = 4, guidance = 0.0, sampler = "dpmpp_2m", schedule_type = "karras")), ("again", dict(steps = 4, guidance = 7.0))) for i in (0, 1)] + [dict(prompt = i, seed = 11, steps = 4, guidance = 0.0, tag = "nolora4") for i in (0, 1)] + [dict(prompt = i, seed = 11, tag = "after") for i in (0, 1)]),
    "folder": (RV, None, grid),
}
try:
    import torch, unsloth, diffusers, numpy as np
    from PIL import Image
    from core.inference import diffusion as d, diffusion_file_recipe as fr
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__; R["has_change"] = hasattr(fr, "apply_few_step_grid")
    if R["has_change"] != (a.state == "head") or str(Path(a.checkout).resolve()) not in str(Path(d.__file__).resolve()): raise RuntimeError(f"wrong tree {d.__file__}")

    def load(name, repo, extra):
        b = d.DiffusionBackend(); t = time.time(); b.begin_load(repo, **extra)
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
            if time.time() - t > 1800: raise TimeoutError(str(b.status())[:800])
            time.sleep(0.5)
        s = b._state; c = dict(s.pipe.scheduler.config)
        R["loads"][name] = dict(s = round(time.time() - t, 1), family = s.family.name, base = s.base_repo, dtype = s.dtype, offload = s.offload_policy, scheduler = type(s.pipe.scheduler).__name__, spacing = c.get("timestep_spacing"), prediction = c.get("prediction_type"), offered = d._state_generation_defaults(s), samplers = [x["id"] for x in b.status().get("samplers") or []]); print(name, json.dumps(R["loads"][name], default = str), flush = True); save(); return b

    def calls(b):
        """The timesteps the U-Net is really asked with."""
        seen = []; u = b._state.pipe.unet; h = u.register_forward_pre_hook(lambda m, args, kw: seen.append(float(torch.as_tensor(args[1] if len(args) > 1 else kw["timestep"]).flatten()[0])), with_kwargs = True); return seen, h
    for name in [c for c in (a.cells or ",".join(CELLS)).split(",") if c]:
        if mins() > a.limit: R["errors"][name] = f"no time left at {mins()} min"; save(); continue
        repo, extra, draws = CELLS[name]
        try:
            if extra is None:
                from huggingface_hub import snapshot_download
                repo, extra = snapshot_download(repo, allow_patterns = ["model_index.json", "*/*.json", "*/*.txt", "*/*.fp16.safetensors"], ignore_patterns = ["*.index.json"]), {}; print(sorted(str(f.relative_to(repo)) for f in Path(repo).rglob("*.safetensors")), flush = True)
            b = load(name, repo, extra); seen, h = calls(b)
            for q in draws:
                q = dict(q); tag = q.pop("tag", None); i = q.pop("prompt"); k = f"{name}{'_' + tag if tag else ''}_p{i}_s{q['seed']}"; red = q.pop("redraw", None); own = R["loads"][name]["offered"]; ask = dict(steps = int(own["steps"]), guidance = own["guidance"], width = 1024, height = 1024, prompt = P[i]); ask.update(q)
                if red: ask.update(init_image = base64.b64encode((ART / f"{name}_p{i}_s{q['seed']}.png").read_bytes()).decode(), strength = red)
                try:
                    seen.clear(); t = time.time(); im = b.generate(**ask)["images"][0].convert("RGB"); px = np.asarray(im); im.save(ART / f"{k}.png")
                    R["pictures"][k] = dict(s = round(time.time() - t, 1), steps = ask["steps"], guidance = ask["guidance"], timesteps = list(seen), std = round(float(px.std()), 1), sha = hashlib.sha256(px.tobytes()).hexdigest()[:16])
                except Exception: R["errors"][k] = traceback.format_exc()[-1500:]
                print(k, json.dumps(R["pictures"].get(k) or R["errors"][k]), flush = True); save()
            h.remove(); b.unload(); del b; gc.collect(); torch.cuda.empty_cache()
        except Exception: R["errors"][name] = traceback.format_exc()[-1800:]; print(name, R["errors"][name], flush = True); save()
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
