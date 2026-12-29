#!/usr/bin/env python3
"""Published VAE and text encoder files beside a single-file model: the file as published, the same file with its names corrected by hand, the model's own component."""
import argparse, hashlib, json, os, shutil, sys, tempfile, time, traceback
from pathlib import Path
H = Path(__file__).resolve().parent / "r38f"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}}; T0 = time.time(); mins = lambda: round((time.time() - T0) / 60, 1)
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1, default = str), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r38f_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r38f_", dir = shared.parent)  # one disk with the files: hard links, Studio refuses a link that leaves its folder
); ART = out.parent / f"r38f_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
import hubpin
os.environ.update(HF_ENDPOINT = hubpin.start(), HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", UNSLOTH_STUDIO_HOME = str(W / "home"), **{k: str(shared / "hf" / v) for k, v in dict(HF_HOME = "", HF_HUB_CACHE = "hub", HF_XET_CACHE = "xet", HF_ASSETS_CACHE = "assets").items()})
sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
# the files have the sha256 of the published ones
FILES = {"krea_dit": ("unsloth/Krea-2-Turbo-FP8", "Krea-2-Turbo-INT8.safetensors", None), "krea_te": ("unsloth/Krea-2-Turbo-FP8", "Krea-2-Turbo-text_encoder-INT8-ConvRot.safetensors", None),
    "klein_dit": ("black-forest-labs/FLUX.2-klein-4B", "flux-2-klein-4b.safetensors", None), "klein_vae": ("manishdashsharma/flux2-klein-4b-gguf", "flux2-vae.safetensors", "868fe7b343cc"),
    "moss_dit": ("Ateeph/MOSS-Image", "diffusion_models/moss_image_sft_int8_convrot.safetensors", None), "moss_te": ("Ateeph/MOSS-Image", "text_encoders/qwen3.5_9b_int8_convrot.safetensors", "32e3787472f7")}


def digest(f):
    h = hashlib.sha256()
    with open(f, "rb") as i:
        while b := i.read(1 << 24): h.update(b)
    return h.hexdigest()


def renamed(src, dst, rule):
    """The same bytes under other names; written without any Studio code. rule(name) None leaves a tensor out."""
    import struct
    with open(src, "rb") as f, open(dst, "wb") as o:
        n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n)); new, off, keep = {}, 0, []
        for k, v in head.items():
            if k == "__metadata__": new[k] = v; continue
            to = rule(k)
            if to is None: continue
            x, y = v["data_offsets"]; new[to] = {**v, "data_offsets": [off, off + y - x]}; off += y - x; keep.append((x, y))
        raw = json.dumps(new).encode(); raw += b" " * (-len(raw) % 8); o.write(struct.pack("<Q", len(raw)) + raw)
        for x, y in keep:
            f.seek(8 + n + x); left = y - x
            while left: b = f.read(min(left, 1 << 24)); o.write(b); left -= len(b)
    return str(dst)


FAM = {"krea": "krea-2", "klein": "flux.2-klein", "moss": "moss-image"}
try:
    from huggingface_hub import hf_hub_download
    F = {}
    for k, (repo, name, s) in FILES.items():
        F[k] = os.path.realpath(hf_hub_download(repo, name, token = False))
        if s: got = digest(F[k]); assert got.startswith(s), (k, got)
    D = {k: W / k for k in ("krea", "klein", "moss")}
    for k, d in D.items(): d.mkdir(); os.link(F[f"{k}_dit"], d / f"{k}.safetensors")
    P = {}
    for k, name in (("krea_te", "Krea-2-Turbo-text_encoder-INT8-ConvRot.safetensors"), ("klein_vae", "flux2-vae.safetensors"), ("moss_te", "qwen3.5_9b_int8_convrot.safetensors")): (W / k).mkdir(); P[k] = str(W / k / name); os.link(F[k], P[k])
    P["klein_vae_fixed"] = renamed(F["klein_vae"], W / "vae_fixed.safetensors", lambda k: k.split(".", 1)[1] if k.startswith(("encoder.quant_conv.", "decoder.post_quant_conv.")) else k)
    P["krea_te_fixed"] = renamed(F["krea_te"], W / "krea_te_fixed.safetensors", lambda k: "model." + k)
    P["moss_te_fixed"] = renamed(F["moss_te"], W / "te_fixed.safetensors", lambda k: None if k.startswith("mtp.") else k); R["files_min"] = mins(); save()
    import torch, unsloth, diffusers, transformers, numpy as np
    from core.inference import diffusion as d
    R["env"] = dict(torch = torch.__version__, diffusers = diffusers.__version__, transformers = transformers.__version__, card = torch.cuda.get_device_name(0)); R["module"] = d.__file__; PICS = {}

    def draw(name, model, base, prompt, size, steps, guidance, **files):
        x = R["pictures"][name] = {"size": size, "steps": steps}; b = d.DiffusionBackend(); t = time.time()
        try:
            b.begin_load(str(D[model]), gguf_filename = f"{model}.safetensors", model_kind = "single_file", family_override = FAM[model], base_repo = base, **files)
            while not b.status().get("loaded"):
                if b._loading is not None and b._loading.error: raise RuntimeError(str(b._loading.error))
                if time.time() - t > 900: raise TimeoutError(str(b.status())[:600])
                time.sleep(0.5)
            s = b._state; x.update(load_s = round(time.time() - t, 1), quant = s.transformer_quant, te = str(getattr(s, "text_encoder_quant", None)), vae_dtype = str(s.pipe.vae.dtype)); t = time.time()
            im = b.generate(prompt = prompt, width = size, height = size, seed = 7, guidance = guidance, steps = steps)["images"][0].convert("RGB"); x["s"] = round(time.time() - t, 1); im.save(ART / f"{name}.png")
            PICS[name] = np.asarray(im).astype(int); x["sha"] = hashlib.sha256(PICS[name].astype("uint8").tobytes()).hexdigest()[:16]
        except Exception as e: x["refused"] = f"{type(e).__name__}: {e}"[:700]
        try: b.unload()
        except Exception: pass
        del b; torch.cuda.empty_cache(); print(name, json.dumps(x, default = str), flush = True); save()

    def against(ref, *names):
        for k in names:
            if k in PICS and ref in PICS: df = abs(PICS[k] - PICS[ref]); R["pictures"][k][f"vs_{ref}"] = {"changed_bytes": int((df > 0).sum()), "of": int(df.size), "mean": round(float(df.mean()), 4), "max": int(df.max())}

    K = ("klein", "black-forest-labs/FLUX.2-klein-4B", "a red fox in fresh snow, morning light, photo"); M = ("moss", "OpenMOSS-Team/MOSS-Image-SFT", "a wooden sailing boat on a calm lake at sunrise, mountains behind, oil painting")
    Q = ("krea", None, "a clay teapot on a wooden table by a window, soft light, photo")
    draw("krea_published", *Q, 1024, 8, 0.0, text_encoder_files = [P["krea_te"]]); draw("krea_names_fixed", *Q, 1024, 8, 0.0, text_encoder_files = [P["krea_te_fixed"]]); draw("krea_own_encoder", *Q, 1024, 8, 0.0)
    against("krea_own_encoder", "krea_published", "krea_names_fixed")
    draw("klein_published", *K, 1024, 4, 1.0, vae_file = P["klein_vae"]); draw("klein_names_fixed", *K, 1024, 4, 1.0, vae_file = P["klein_vae_fixed"]); draw("klein_own_vae", *K, 1024, 4, 1.0); draw("klein_own_vae_again", *K, 1024, 4, 1.0)
    against("klein_own_vae", "klein_published", "klein_names_fixed", "klein_own_vae_again")
    draw("moss_published", *M, 768, 20, 3.0, text_encoder_files = [P["moss_te"]]); draw("moss_names_fixed", *M, 768, 20, 3.0, text_encoder_files = [P["moss_te_fixed"]]); draw("moss_own_encoder", *M, 768, 20, 3.0)
    against("moss_own_encoder", "moss_published", "moss_names_fixed")
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = mins(); save(); sys.stdout.flush(); os._exit(0)
