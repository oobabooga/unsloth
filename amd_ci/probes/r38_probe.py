#!/usr/bin/env python3
"""Chroma1-HD as Studio loads it by itself, with a published LoRA in FLUX.1's original layer names: no LoRA, the published file, strength 0, the same LoRA in diffusers' names."""
import argparse, hashlib, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r38"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r38_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r38_")); ART = out.parent / f"r38_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
be = Path(a.checkout) / "studio" / "backend"; sys.path.insert(0, str(be))
PROMPT = "an old harbour town at dawn, fishing boats, lanterns, anime style digital painting"; REPO = "lodestones/Chroma1-HD"
try:
    from huggingface_hub import hf_hub_download, snapshot_download
    snapshot_download(REPO, allow_patterns = ["model_index.json", "scheduler/*", "text_encoder/*", "tokenizer/*", "transformer/*", "vae/*"], token = False, max_workers = 4)
    src = Path(hf_hub_download("bunnycore/Chroma-Aesthetic", "chroma_art.safetensors", revision = "dfdb3b86ad5c99fc28b0693927ed1f668655ee9f", token = False)); L = W / "loras"; L.mkdir()
    shutil.copyfile(src, L / "chroma_art.safetensors"); h = hashlib.sha256((L / "chroma_art.safetensors").read_bytes()).hexdigest(); assert h == "bd5106b0be30e7787bffff031941549f059ccc4593f5c806e44cc9e52048c6ba", h
    import other_names; R["other_names_layers"] = other_names.write(src, L / "other_names.safetensors"); R["files_min"] = mins(); save()
    import torch, unsloth, diffusers, numpy as np
    from core.inference import diffusion as d, diffusion_lora as dl
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__; dl.loras_dir = lambda: L
    b = d.DiffusionBackend(); t = time.time(); b.begin_load(REPO)
    while not b.status().get("loaded"):
        if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error)[-1500:])
        if time.time() - t > 1200: raise TimeoutError(str(b.status())[:800])
        time.sleep(0.5)
    s = b._state; R["load"] = dict(s = round(time.time() - t, 1), family = s.family.name, quant = s.transformer_quant, offload = s.offload_policy, device = str(s.device), speed = str(s.speed_optims)[:300]); save(); print(json.dumps(R["load"]), flush = True)
    PICS = {}

    def draw(name, loras, size, steps = 26):
        t = time.time(); x = R["pictures"][name] = {"size": size, "steps": steps}
        try: im = b.generate(prompt = PROMPT, width = size, height = size, seed = 11, guidance = 3.5, steps = steps, loras = loras)["images"][0].convert("RGB")
        except Exception as e: x["refused"] = f"{type(e).__name__}: {e}"[:800]; im = None
        x["s"] = round(time.time() - t, 1)
        if im is not None:
            im.save(ART / f"{name}.png"); PICS[name] = np.asarray(im).astype(int); x["sha"] = hashlib.sha256(PICS[name].astype("uint8").tobytes()).hexdigest()[:16]; tr = b._state.pipe.transformer
            x["lora_layers"] = sum(1 for m in tr.modules() if "lora_A" in m._modules and len(m._modules["lora_A"])); x["active"] = d._active_lora_pairs(b._state.pipe)
        print(name, json.dumps(x, default = str), flush = True); save(); return im

    draw("short_none", [], 512, 4); draw("short_published", [("chroma_art", 1.0)], 512, 4)   # the short cell: does it load at all
    if a.state == "head" and "refused" in R["pictures"]["short_published"]: raise RuntimeError("the branch refuses the file, nothing more to draw")
    note = shared / "size.txt"
    if not note.exists(): draw("short_none_2", [], 512, 4); per = R["pictures"]["short_none_2"]["s"] / 4; R["s_per_step_512"] = per; note.write_text("1024" if per * 4.5 * 26 * 5 < 1700 else "768")
    n = int(note.read_text())
    draw("none", [], n); draw("published", [("chroma_art", 1.0)], n)
    if a.state == "head": draw("published_strength_0", [("chroma_art", 0.0)], n)
    draw("other_names", [("other_names", 1.0)], n)
    ref = PICS.get("other_names")
    for k in ("none", "published", "published_strength_0"):
        if k in PICS and ref is not None: df = abs(PICS[k] - ref); R["pictures"][k]["vs_other_names"] = {"changed_bytes": int((df > 0).sum()), "of": int(df.size), "mean": round(float(df.mean()), 3)}
    b.unload()
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); save(); sys.stdout.flush(); os._exit(0)
