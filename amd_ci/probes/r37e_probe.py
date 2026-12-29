#!/usr/bin/env python3
"""A published FLUX.3 klein LoRA keeps Q, K and V in one layer. Pictures of the Vulkan engine: no LoRA, the same LoRA in separate layers (twice), the file as this checkout hands it over (strength 1 and 0)."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tempfile, time, traceback, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "r37e"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout", required = True); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "pictures": {}}; T0 = time.time()
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
shared = Path(os.environ.get("RUNNER_TEMP") or tempfile.gettempdir()) / "r37e_files"; shared.mkdir(parents = True, exist_ok = True); W = Path(tempfile.mkdtemp(prefix = "r37e_")); ART = out.parent / f"r37e_{a.state}"; ART.mkdir(parents = True, exist_ok = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
os.environ.update(UNSLOTH_STUDIO_HOME = str(W / "home"), HF_HUB_OFFLINE = "1"); sys.path.insert(0, str(Path(a.checkout) / "studio" / "backend"))
TAG = "master-982-0518b34-u44c0022"; FILES = {"dit": ("unsloth/flux-3-image-klein-base-GGUF", "flux-3-image-klein-base-Q4_K_M.gguf", "48f0d62520451158f309de2fd38d8540a817d76a8fb104c082ff47397734a8c3"),
    "vae": ("unsloth/flux-3-image-klein-base-FP8", "vae/diffusion_pytorch_model.safetensors", None), "llm": ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf", None),
    "lora": ("liseolb9-eng/web2n-flux3-klein-lora", "web2n_flux3klein_step0750.safetensors", "879f8a82ff14159aa0a39594961ccf5e7706db1d0c2da9f7756313a987f05f91")}
NAMES = {"single_blocks.": "single_transformer_blocks.", "content_mode_blocks.": "mode_blocks."}
LEAF = {"q_proj": "attn.to_q", "k_proj": "attn.to_k", "v_proj": "attn.to_v", "attn_out": "attn.to_out.0", "mlp_in": "ff.linear_in", "mlp_out": "ff.linear_out"}


def curl(url, dst): subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(dst) + ".part", url], check = True, env = ENV); os.replace(str(dst) + ".part", dst)


def digest(f):
    h = hashlib.sha256()
    with open(f, "rb") as i:
        while b := i.read(1 << 24): h.update(b)
    return h.hexdigest()


def separate(src, dst):
    """Written without any Studio code."""
    from safetensors.torch import load_file, save_file
    state, new = load_file(str(src)), {}
    for key in [k for k in state if k.endswith(".lora_down.weight")]:
        stem = key[: -len(".lora_down.weight")]; block, leaf = stem.removeprefix("diffusion_model.").rsplit(".", 1)
        for old, name in NAMES.items():
            if block.startswith(old): block = name + block[len(old):]
        x, y = state[key], state[stem + ".lora_up.weight"]
        for name, rows in (zip(("q_proj", "k_proj", "v_proj"), y.chunk(3)) if leaf == "qkv" else ((leaf, y),)):
            to = f"transformer.{block}.{LEAF[name]}"; new[to + ".lora_down.weight"], new[to + ".lora_up.weight"], new[to + ".alpha"] = x.clone(), rows.contiguous().clone(), state[stem + ".alpha"].clone()
    save_file(new, str(dst)); return len(new) // 3


try:
    M = {k: shared / f"{k}_{Path(n).name}" for k, (_, n, _s) in FILES.items()}
    if not (shared / "done").exists():
        import hubpin; base = hubpin.start()
        for k, (repo, name, s) in FILES.items():
            if not M[k].exists(): curl(f"{base}/{repo}/resolve/main/{name}", M[k])
            if s: assert digest(M[k]) == s, k
        curl(f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip", shared / "sd.zip"); assert digest(shared / "sd.zip") == "1478297119542be9d837c91890e3cf96264aad3487edb693b4aaa3d74f89a609"
        (shared / "done").write_text("ok")
    R["files_min"] = round((time.time() - T0) / 60, 1); save()
    with zipfile.ZipFile(shared / "sd.zip") as z: z.extractall(W / "sd")
    cli = next((W / "sd").rglob("sd-cli")); cli.chmod(0o755); L = W / "loras"; L.mkdir()
    R["separate_layers"] = separate(M["lora"], L / "separate.safetensors")
    from core.inference import diffusion_lora as dl; R["module"] = dl.__file__
    made = dl.write_native_lora_copy(str(M["lora"]), L / "as_studio.safetensors", "flux.3-klein-base")
    if not made: shutil.copyfile(M["lora"], L / "as_studio.safetensors")
    import numpy as np; from PIL import Image
    pics = {}
    for name, tag in (("none", ""), ("separate", " <lora:separate:1>"), ("separate_again", " <lora:separate:1>"), ("as_studio", " <lora:as_studio:1>"), ("as_studio_0", " <lora:as_studio:0>")):
        t = time.time(); f = ART / f"{name}.png"
        cmd = [cli, "--diffusion-model", M["dit"], "--vae", M["vae"], "--llm", M["llm"], "--lora-model-dir", L, "-p", "web2n, a lighthouse on a cliff at sunset, detailed illustration" + tag, "-W", 512, "-H", 512, "--seed", 9, "--steps", 20, "--cfg-scale", 4, "--diffusion-fa", "-o", f, "-v"]
        q = subprocess.run([str(c) for c in cmd], env = {**ENV, "LD_LIBRARY_PATH": str(cli.parent)}, capture_output = True, text = True, errors = "replace", timeout = 900); g = q.stdout + q.stderr; (ART / f"{name}.log").write_text(g[-400000:], encoding = "utf-8")
        x = R["pictures"][name] = {"s": round(time.time() - t, 1), "rc": q.returncode, "copy": bool(made) if "studio" in name else None, "log": [l[-160:] for l in g.splitlines() if re.search(r"lora.*(tensor|applied|unused)|Vulkan0.*(Radeon|AMD)", l, re.I)][:6]}
        if f.exists():
            pics[name] = np.asarray(Image.open(f).convert("RGB")).astype(int); x["sha"] = hashlib.sha256(pics[name].astype("uint8").tobytes()).hexdigest()[:16]
            if "separate" in pics: d = abs(pics[name] - pics["separate"]); x["vs_separate"] = {"changed_bytes": int((d > 0).sum()), "mean": round(float(d.mean()), 3)}
        else: x["error"] = g[-600:]
        print(name, json.dumps(x), flush = True); save()
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
if a.state == "head": shutil.rmtree(shared, ignore_errors = True)
shutil.rmtree(W, ignore_errors = True); R["min"] = round((time.time() - T0) / 60, 1); save()
