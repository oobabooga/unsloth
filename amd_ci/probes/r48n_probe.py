#!/usr/bin/env python3
"""A model folder that keeps the original's name: a plain copy and one with a LoRA merged into its weights, on main (base) and with the change (head)."""
import argparse, gc, hashlib, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r48n"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); p.add_argument("--cells", default = ""); p.add_argument("--model", default = "klein"); p.add_argument("--limit", type = float, default = 35); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}, "errors": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r48n_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r48n_")); ART = out.parent / f"r48n_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
print("free GB", round(shutil.disk_usage(shared).free / 1e9), flush = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
M, LORA, NAME, PIPE, KW = ("unsloth/Z-Image-Turbo", os.environ.get("R48N_LORA", "tarn59/pixel_art_style_lora_z_image_turbo"), "Z-Image-Turbo", "ZImagePipeline", dict(steps = 8, guidance = 0.0)) if a.model == "zimage" else ("unsloth/FLUX.2-klein-4B", "adirik/pixel-art-lora-flux.2-klein-4B", "FLUX.2-klein-4B", "Flux2KleinPipeline", dict(steps = 4, guidance = 1.0)); ORIGINAL = {"Z-Image-Turbo": "Tongyi-MAI/"}.get(NAME, "black-forest-labs/") + NAME
P = ["A red fox in fresh snow in front of a small wooden cabin, morning light", "A narrow street in an old town after rain at night, lanterns, wet cobblestones"]
CELLS = {"hub_int8": ("hub", dict(transformer_quant = "int8")), "copy_int8": ("copy", dict(transformer_quant = "int8")), "own_int8": ("own", dict(transformer_quant = "int8")), "own_int8_again": ("own", dict(transformer_quant = "int8")), "hub_auto": ("hub", {}), "copy_auto": ("copy", {}), "own_auto": ("own", {}), "own_auto_again": ("own", {}), "own_dense": ("own", dict(transformer_quant = "none"))}
try:
    import torch, unsloth, diffusers, numpy as np
    from huggingface_hub import snapshot_download
    from core.inference import diffusion as d
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); has = (Path(a.checkout) / "studio/backend/core/inference/diffusion_own_weights.py").exists()
    if has != (a.state == "head") or str(Path(a.checkout).resolve()) not in str(Path(d.__file__).resolve()): raise RuntimeError(f"wrong tree {d.__file__}")
    snap = Path(snapshot_download(M, allow_patterns = ["model_index.json", "*/*.json", "*/*.txt", "*/*.jinja", "*/*.safetensors"], ignore_patterns = ["variants/*"])); copy, own = shared / "copy" / NAME, shared / "own" / NAME
    if not (shared / "ready").exists():
        for root in (copy, own):
            shutil.rmtree(root, ignore_errors = True)
            for f in snap.rglob("*"):
                if f.is_file() and not (root == own and f.parent.name == "transformer"): t = root / f.relative_to(snap); t.parent.mkdir(parents = True, exist_ok = True); os.link(f.resolve(), t) if f.suffix == ".safetensors" else shutil.copy(f.resolve(), t)
        pipe = getattr(diffusers, PIPE).from_pretrained(str(copy), text_encoder = None, tokenizer = None, vae = None, torch_dtype = torch.bfloat16)
        pipe.load_lora_weights(LORA); pipe.fuse_lora(lora_scale = 1.0); pipe.unload_lora_weights(); pipe.transformer.save_pretrained(str(own / "transformer"), max_shard_size = "3GB"); del pipe; gc.collect(); (shared / "ready").write_text("1")
    print("folders", {q: sorted((f.name, f.stat().st_size) for f in (q / "transformer").iterdir()) for q in (copy, own)}, mins(), "min", flush = True)
    if has:
        from core.inference import diffusion_own_weights as ow
        for n, q in (("copy", copy), ("own", own)):
            t = time.perf_counter(); v = ow.keeps_own_weights(str(q), ORIGINAL); t1 = time.perf_counter() - t; t = time.perf_counter(); ow.keeps_own_weights(str(q), ORIGINAL); R["check_" + n] = dict(own = v, first_s = round(t1, 3), later_s = round(time.perf_counter() - t, 5)); print(n, R["check_" + n], flush = True)
    where = dict(hub = M, copy = str(copy), own = str(own))
    for name in [c for c in (a.cells or ",".join(CELLS)).split(",") if c]:
        if mins() > a.limit: R["errors"][name] = f"no time left at {mins()} min"; save(); continue
        kind, extra = CELLS[name]
        try:
            torch.cuda.reset_peak_memory_stats(); b = d.DiffusionBackend(); t = time.time(); b.begin_load(where[kind], **extra)
            while not b.status().get("loaded"):
                if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
                if time.time() - t > 1500: raise TimeoutError(str(b.status())[:800])
                time.sleep(0.25)
            s = b.status(); tr = b._state.pipe.transformer; R["loads"][name] = dict(s = round(time.time() - t, 1), family = b._state.family.name, hosted = str(getattr(tr, "_unsloth_prequant_path", None))[-90:], quant = s.get("transformer_quant"), resolved = s.get("resolved"), notice = s.get("load_notice"), offload = b._state.offload_policy, load_peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)); print(name, json.dumps(R["loads"][name], default = str), flush = True); save()
            for i in range(2):
                torch.cuda.reset_peak_memory_stats(); t = time.time(); im = b.generate(prompt = P[i], seed = 11, **KW, width = 1024, height = 1024)["images"][0].convert("RGB"); px = np.asarray(im); im.save(ART / f"{name}_p{i}.png")
                R["pictures"][f"{name}_p{i}"] = dict(s = round(time.time() - t, 1), std = round(float(px.std()), 1), sha = hashlib.sha256(px.tobytes()).hexdigest()[:16], peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)); print(name, i, R["pictures"][f"{name}_p{i}"], flush = True); save()
            b.unload(); del b, tr; gc.collect(); torch.cuda.empty_cache()
        except Exception: R["errors"][name] = traceback.format_exc()[-1800:]; print(name, R["errors"][name], flush = True); save()
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); R["done"] = True; save(); sys.stdout.flush(); os._exit(0)
