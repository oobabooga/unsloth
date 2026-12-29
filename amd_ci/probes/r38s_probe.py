#!/usr/bin/env python3
"""A LoRA picked after Speed has compiled a 16-bit model: pictures without one until it is compiled, then with it, then without it again; against a fresh load with the LoRA."""
import argparse, hashlib, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r38s"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}, "loads": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r38s_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r38s_")); ART = out.parent / f"r38s_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
LORAS = {"klein": ("adirik/pixel-art-lora-flux.2-klein-4B", "pixelart_lora.safetensors"), "sprite": ("Limbicnation/pixel-art-lora", "pytorch_lora_weights.safetensors")}
MODELS = {"klein": dict(repo = "black-forest-labs/FLUX.2-klein-4B", load = dict(transformer_quant = "off"), prompt = "PXART4. A pixel art of a red fox in fresh snow in front of a small cabin", steps = 4, guidance = 1.0),
    "sdxl": dict(repo = "stabilityai/stable-diffusion-xl-base-1.0", load = {}, prompt = "pixel art, a red fox in fresh snow in front of a small cabin", steps = 14, guidance = 6.0)}
try:
    from huggingface_hub import hf_hub_download
    L = W / "loras"; L.mkdir()
    for k, (repo, name) in LORAS.items(): shutil.copyfile(hf_hub_download(repo, name, token = False), L / f"{k}_style.safetensors")
    import torch, unsloth, diffusers, numpy as np
    from core.inference import diffusion as d, diffusion_lora as dl
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__; dl.loras_dir = lambda: L; PICS = {}

    def load(name, m, **extra):
        b = d.DiffusionBackend(); t = time.time(); b.begin_load(m["repo"], **{**m["load"], **extra})
        while not b.status().get("loaded"):
            if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
            if time.time() - t > 1200: raise TimeoutError(str(b.status())[:800])
            time.sleep(0.2)
        s = b._state; R["loads"][name] = dict(s = round(time.time() - t, 1), family = s.family.name, quant = s.transformer_quant, dtype = s.dtype, offload = s.offload_policy, speed = str(s.speed_optims)[:300]); print(name, json.dumps(R["loads"][name]), flush = True); save(); return b

    def drop(b): b.unload(); torch.cuda.empty_cache()

    def draw(b, m, name, lora = None, seed = 11):
        t = time.time(); x = R["pictures"][name] = {}
        try:
            im = b.generate(prompt = m["prompt"], width = 1024, height = 1024, seed = seed, guidance = m["guidance"], steps = m["steps"], loras = [(lora, 1.0)] if lora else None)["images"][0].convert("RGB"); x["s"] = round(time.time() - t, 1)
            x["std"] = round(float(np.asarray(im).std()), 1); im.save(ART / f"{name}.png"); PICS[name] = np.asarray(im).astype(int); x["sha"] = hashlib.sha256(PICS[name].astype("uint8").tobytes()).hexdigest()[:16]
        except Exception as e: x["s"] = round(time.time() - t, 1); x["refused"] = f"{type(e).__name__}: {e}"[:500]
        s = b._state; q = b.status(); x.update(compiled = "compiled" in s.speed_optims, bg = getattr(s.bg_compile, "state", None), active = d._active_lora_pairs(s.pipe), fused = str(getattr(s.pipe, "_unsloth_lora_fuse_status", None)), supports_lora = q.get("supports_lora"), graphs = d.dynamo_graph_count() if hasattr(d, "dynamo_graph_count") else None)
        print(name, json.dumps(x, default = str), flush = True); save()

    def against(ref, *names):
        for k in names:
            if k in PICS and ref in PICS: df = abs(PICS[k] - PICS[ref]); R["pictures"][k].setdefault("vs", {})[ref] = {"changed_bytes": int((df > 0).sum()), "of": int(df.size), "mean": round(float(df.mean()), 4), "max": int(df.max())}

    if a.state == "head":
        R["times"] = {}; m = MODELS["klein"]; f = "klein_style"; b = load("klein_auto", m)
        for i in range(1, 7): draw(b, m, f"klein_x_none_{i}")
        for r in (1, 2, 3):
            for n, l in (("lora", f), ("lora_again", f), ("off", None), ("off_again", None), ("off_third", None)): draw(b, m, f"klein_x_{n}_{r}", l)
        drop(b); del b
        for r in (1, 2, 3): t = time.time(); b = load(f"klein_reload_{r}", m); draw(b, m, f"klein_reload_lora_{r}", f); R["times"][f"reload_and_lora_{r}"] = round(time.time() - t, 1); drop(b); del b
        R["times"].update({f"switch_{r}": R["pictures"][f"klein_x_lora_{r}"]["s"] for r in (1, 2, 3)}); save()
        # a published LoRA whose saved settings ask for 16 times its weights, in plain diffusers, as its page says
        P = "pixel art sprite, a brave knight in shining armor, game asset, transparent background"; path = str(L / "sprite_style.safetensors"); R["sprite"] = {}
        def cell(name, fn):
            try:
                fn(); im = q(prompt = P, num_inference_steps = 4, guidance_scale = 1.0, height = 512, width = 512, generator = torch.Generator("cuda").manual_seed(11)).images[0].convert("RGB"); im.save(ART / f"sprite_{name}.png")
                R["sprite"][name] = {"std": round(float(np.asarray(im).std()), 1), "scales": sorted({round(float(v), 4) for x in q.transformer.modules() if isinstance(getattr(x, "scaling", None), dict) for v in x.scaling.values()})}
            except Exception: R["sprite"][name] = {"error": traceback.format_exc()[-900:]}
            print(name, R["sprite"][name], flush = True); save()
        q = diffusers.Flux2KleinPipeline.from_pretrained(m["repo"], torch_dtype = torch.bfloat16).to("cuda")
        cell("no_lora", lambda: None); cell("diffusers_as_saved", lambda: q.load_lora_weights(path, adapter_name = "s")); cell("diffusers_weights_times_1", lambda: q.set_adapters(["s"], [1 / 16])); cell("diffusers_weights_times_2", lambda: q.set_adapters(["s"], [1 / 8]))
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); save(); sys.stdout.flush(); os._exit(0)
