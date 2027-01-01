#!/usr/bin/env python3
"""The native engine on Vulkan: step grids for Wan clips against the full model in PyTorch, and text encoder files for FLUX.2 klein pictures. Base state only; plan.json says which cells."""
import argparse, base64, gc, hashlib, io, json, os, re, shutil, socket, subprocess, sys, time, traceback, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "r40e"; sys.path.insert(0, str(H)); PLAN = json.loads((H / "plan.json").read_text())
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); a, _ = p.parse_known_args()
out = Path(a.out).resolve(); R = {"state": a.state, "cells": [], "sum": []}; T0 = time.time(); mins = lambda: (time.time() - T0) / 60
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "base": sys.exit(0)
W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "r40e"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "r40e"; ART.mkdir(exist_ok = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
def note(x): R["sum"].append(str(x)); print(f"[{time.time() - T0:5.0f}s]", x, flush = True); save()
ZIP = ("https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-u948c5de/sd-master-982-0518b34-u948c5de-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip", "2cc0c00b2423db7f6598af5a0e5334cac7d238dceeb4480efad9cd4d7dd1e8b6")
Q3 = lambda n, q: (f"unsloth/Qwen3-{n}B-GGUF", f"Qwen3-{n}B-{q}.gguf"); U5 = ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q8_0.gguf"); QS = "QuantStack/Wan2.2-T2V-A14B-GGUF"
FILES = {"wan5": {"diffusion-model": ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"), "vae": ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors"), "t5xxl": U5},
 "wan21": {"diffusion-model": ("samuelchristlie/Wan2.1-T2V-1.3B-GGUF", "Wan2.1-T2V-1.3B-Q8_0.gguf"), "vae": (QS, "VAE/Wan2.1_VAE.safetensors"), "t5xxl": U5},
 "turbo5": {"diffusion-model": ("hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF", "Wan2_2-TI2V-5B-Turbo-Q4_K_M.gguf"), "vae": ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors"), "t5xxl": U5},
 "fastwan5": {"diffusion-model": ("Green-Sky/FastWan2.2-TI2V-5B-FullAttn-GGUF", "FastWan2.2-TI2V-5B-q6_k.gguf"), "vae": ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors"), "t5xxl": U5},
 "a14b": {"diffusion-model": (QS, "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf"), "high-noise-diffusion-model": (QS, "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf"), "vae": (QS, "VAE/Wan2.1_VAE.safetensors"), "t5xxl": U5},
 "klein4": {"diffusion-model": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), "vae": ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors")},
 "klein9": {"diffusion-model": ("unsloth/FLUX.2-klein-9B-GGUF", "flux-2-klein-9b-Q4_K_M.gguf"), "vae": ("unsloth/FLUX.2-klein-9B", "vae/diffusion_pytorch_model.safetensors")}}
VP = ["A golden retriever runs along a beach at sunset, waves in the background, tracking shot", "A busy night market in the rain, neon signs reflected on wet asphalt, people walk past with umbrellas, slow dolly shot", "An elderly potter shapes a clay bowl on a spinning wheel, close up of the hands, warm workshop light",
 "A red vintage tram climbs a steep street in the rain, people wait at the stop, static camera", "A chef tosses vegetables in a flaming pan in a restaurant kitchen, close up", "A hot air balloon drifts over green hills at sunrise, slow aerial shot", "Two children build a sandcastle, one of them pours water from a yellow bucket", "A black cat jumps from a wooden table onto a window sill, afternoon light", "A steam locomotive crosses a stone bridge in the mountains, autumn trees, wide shot", "A violinist plays on a dark stage under one spotlight, camera circles slowly", "A hummingbird hovers in front of a purple flower, blurred garden behind it", "Ocean waves break against a lighthouse during a storm, grey sky, handheld camera",
 "A campfire burns in a forest clearing at night, sparks rise into the black sky, static camera", "Rain falls on an empty city street at night, neon signs are reflected in the puddles, slow dolly shot", "An eagle glides past a snowy mountain ridge in bright midday sun, wide aerial shot",
 "White curtains move in the wind at an open window, a vase with daisies on a white table, soft daylight", "A parrot with red, blue and yellow feathers sits on a branch in the rainforest and turns its head, close up", "A brown horse gallops across a dry plain, dust flies up behind it, fast tracking shot",
 "Five sheep and two dogs walk along a narrow country road between stone walls, soft morning light", "A wooden market stall full of apples, pears, small glass jars and bunches of herbs, slow dolly shot"]
IP = ["a red fox standing in fresh snow at sunrise, soft light, sharp fur", "a small bookshop front with a wooden sign that reads \"OPEN LATE\", evening, warm windows", "portrait of an old fisherman with a grey beard and a yellow raincoat, overcast light", "a glass teapot with green tea on a marble table, steam, studio light", "an isometric drawing of a tiny kitchen, pastel colours, clean lines", "three cats on a sofa: one black, one white and one orange, from left to right", "a mountain lake with a red canoe, mist, pine trees, wide view", "a poster with the words \"SUMMER FAIR\" in large blue letters above a ferris wheel", "a watercolour painting of a lighthouse in a storm", "a robot made of old clocks sits on a park bench and feeds pigeons", "a plate with five strawberries and two slices of lemon, seen from above", "a narrow street in an old town after rain, bicycles against a wall, blue hour"]
NEG = "blurry, low quality, distorted, static"
import numpy as np
def server(files, extra = ()):
    global SRV
    stop()
    with socket.socket() as k: k.bind(("127.0.0.1", 0)); port = k.getsockname()[1]
    log = ART / f"engine_{len(list(ART.glob('engine_*')))}.log"; e = W / "empty"; e.mkdir(exist_ok = True); exe = EXE or W / "engine" / "sd-server"
    q = subprocess.Popen([str(x) for x in [exe, *(x for k, v in files.items() for x in ("--" + k, v)), "--listen-ip", "127.0.0.1", "--listen-port", port, "--lora-model-dir", e, "--embd-dir", e, "-v", "--rng", "cpu", "--diffusion-fa", *extra]], stdout = open(log, "wb"), stderr = subprocess.STDOUT, env = {**ENV, "LD_LIBRARY_PATH": str(exe.parent)})
    SRV = (q, port, log)
    for _ in range(600):
        if q.poll() is not None: raise RuntimeError("engine ended: " + log.read_text("utf-8", "replace")[-800:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/sdcpp/v1/capabilities", timeout = 5).read(); return
        except OSError: time.sleep(0.5)
    raise RuntimeError("engine does not answer")
SRV = EXE = None
def stop():
    global SRV
    if SRV: SRV[0].kill(); SRV[0].wait(60); SRV = None
def ask(path, body = None, raw = False):
    b = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{SRV[1]}/sdcpp/v1/{path}", data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json"}), timeout = 300).read(); return b if raw else json.loads(b)
def job(kind, body, limit = 2400):
    at = len(SRV[2].read_text("utf-8", "replace")); t = time.time(); j = ask(kind, body)["id"]
    while True:
        time.sleep(0.3)
        if SRV[0].poll() is not None: raise RuntimeError(f"engine ended {SRV[0].returncode}: " + SRV[2].read_text("utf-8", "replace")[-500:])
        k = ask(f"jobs/{j}")
        if k["status"] in ("completed", "failed", "cancelled"): break
        if time.time() - t > limit: raise RuntimeError("too slow")
    if k["status"] != "completed": raise RuntimeError(str(k.get("error"))[:300])
    return j, k, time.time() - t, SRV[2].read_text("utf-8", "replace")[at:].replace("\r", "\n")
def frames(b):
    import av
    with av.open(io.BytesIO(b)) as c: return np.stack([f.to_ndarray(format = "rgb24") for f in c.decode(video = 0)])
def colour(v):
    """Brightness, contrast (spread of the brightness in a frame) and saturation (largest minus smallest channel), 0 to 255, mean over frames."""
    z = [(f @ np.array([0.299, 0.587, 0.114], np.float32), (f.max(-1) - f.min(-1))) for f in (x.astype(np.float32) for x in v)]
    return {"bright": round(float(np.mean([y.mean() for y, _ in z])), 1), "contrast": round(float(np.mean([y.std() for y, _ in z])), 1), "satur": round(float(np.mean([c.mean() for _, c in z])), 1)}
def keep(v, name):
    """The whole clip as a small mp4 beside the sheets."""
    import av
    try:
        with av.open(str(ART / f"{name}.mp4"), "w") as c:
            q = c.add_stream("libx264", rate = 24); q.height, q.width = v.shape[1:3]; q.pix_fmt = "yuv420p"; q.options = {"crf": "14"}
            for f in v: c.mux(q.encode(av.VideoFrame.from_ndarray(f, format = "rgb24")))
            c.mux(q.encode())
    except Exception as x: note(f"clip {name} not kept: {type(x).__name__}: {str(x)[:200]}")
NET = None
def lpips_of(x, y):
    """Mean over frames; uint8 (n, h, w, 3)."""
    global NET
    import torch, lpips
    if NET is None: NET = lpips.LPIPS(net = "alex", verbose = False).cuda()
    f = lambda v: torch.from_numpy(np.ascontiguousarray(v)).permute(0, 3, 1, 2).float().cuda() / 127.5 - 1
    with torch.no_grad(): return [round(float(NET(f(x[i:i + 1]), f(y[i:i + 1]))), 4) for i in range(len(x))]
def sheet(rows, name, size = 416):
    from PIL import Image, ImageDraw
    ims = [[Image.fromarray(v).resize((size, round(size * v.shape[0] / v.shape[1]))) for v in r] for _, r in rows]; w, h = ims[0][0].size; S = Image.new("RGB", (w * len(ims[0]), (h + 18) * len(ims)), "white")
    for y, (label, _) in enumerate(rows):
        ImageDraw.Draw(S).text((4, y * (h + 18) + 3), label, fill = "black")
        for x, im in enumerate(ims[y]): S.paste(im, (x * w, y * (h + 18) + 18))
    S.save(ART / f"{name}.jpg", quality = 88)
def fetch(files):
    import hubpin
    global BASE
    if BASE is None: BASE = hubpin.start()
    d = {}; t = time.time()
    for k, (repo, n) in files.items():
        q = W / "m" / repo.replace("/", "--") / n
        if not q.exists(): q.parent.mkdir(parents = True, exist_ok = True); patient(subprocess.run, ["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(q), f"{BASE}/{repo}/resolve/main/{n}"], check = True, env = ENV)
        d[k] = q
    note(f"files: {sum(q.stat().st_size for q in d.values()) >> 20} MiB in {time.time() - t:.0f} s"); return d
BASE = None
def patient(f, *a_, **k_):
    """The runners share one address: a spent request quota (429) comes back within five minutes."""
    for n in range(40):
        try: return f(*a_, **k_)
        except Exception as x:
            if n == 39 or not re.search(r"429|rate limit|50[234]|CalledProcessError|LocalEntryNotFound|timed out", f"{type(x).__name__} {x}", re.I): raise
            print(f"[{time.time() - T0:5.0f}s] the Hub is busy ({type(x).__name__}), asking again in 75 s", flush = True); time.sleep(75)
def wan(g):
    """arms: name -> sample_params of the engine; the reference is UniPC in PyTorch from the same noise."""
    import torch, diffusers
    from diffusers import AutoencoderKLWan, GGUFQuantizationConfig, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
    global EXE
    if g.get("patch"): EXE = engine(g["patch"])
    moe = g["model"] == "a14b"; w21 = g["model"] == "wan21"; fast = g["model"] in ("turbo5", "fastwan5"); repo = "Wan-AI/Wan2.2-T2V-A14B-Diffusers" if moe else "Wan-AI/Wan2.1-T2V-1.3B-Diffusers" if w21 else "Wan-AI/Wan2.2-TI2V-5B-Diffusers"; shift = 5.0 if moe else 8.0; cfg = g["cfg"]; w, h, n = g["size"]; steps = g["steps"]; M = fetch({**FILES[g["model"]], **({"diffusion-model": tuple(g["file"])} if g.get("file") else {})}); REF = {}
    if g.get("noref"):
        for i in g["prompts"]: REF[i] = np.zeros((n, h, w, 3), np.uint8)
    else:
        bf = torch.bfloat16; t = time.time(); os.environ.update(HF_ENDPOINT = BASE, HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HOME = str(W / "hf"), HF_HUB_CACHE = str(W / "hf/hub"))
        from huggingface_hub import snapshot_download, constants
        constants.ENDPOINT = BASE; snap = patient(snapshot_download, repo, endpoint = BASE, token = False, cache_dir = str(W / "hf/hub"), allow_patterns = ["*.json", "tokenizer/*", "text_encoder/*", "vae/*"] + ([] if moe or fast else ["transformer/*"])); note(f"PyTorch files in {time.time() - t:.0f} s")
        kw = {}
        if moe:
            for k, f in (("transformer", "high-noise-diffusion-model"), ("transformer_2", "diffusion-model")): kw[k] = WanTransformer3DModel.from_single_file(str(M[f]), quantization_config = GGUFQuantizationConfig(compute_dtype = bf), config = snap, subfolder = k, torch_dtype = bf)
        if g["model"] == "fastwan5": kw["transformer"] = WanTransformer3DModel.from_pretrained(patient(snapshot_download, "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers", endpoint = BASE, token = False, cache_dir = str(W / "hf/hub"), allow_patterns = ["transformer/*"]), subfolder = "transformer", torch_dtype = bf)
        elif fast: kw["transformer"] = WanTransformer3DModel.from_single_file(str(M["diffusion-model"]), quantization_config = GGUFQuantizationConfig(compute_dtype = bf), config = snap, subfolder = "transformer", torch_dtype = bf)
        pipe = WanPipeline.from_pretrained(snap, vae = AutoencoderKLWan.from_pretrained(snap, subfolder = "vae", torch_dtype = torch.float32), torch_dtype = bf, **kw).to("cuda"); pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift = shift); pipe.set_progress_bar_config(disable = True)
        if g.get("tiling"): pipe.vae.enable_tiling()
        note(f"PyTorch {torch.__version__} diffusers {diffusers.__version__} on {torch.cuda.get_device_name(0)}, boundary {pipe.config.get('boundary_ratio')}")
        import contextlib
        if g.get("dmd"): import video_dmd
        if g.get("exact"):
            # Step numbers of the grid itself instead of whole numbers.
            sch = pipe.scheduler; whole = sch.set_timesteps
            def unrounded(*a_, **k_): whole(*a_, **k_); sch.timesteps = (sch.sigmas[:-1] * 1000).to(sch.timesteps.device, torch.float32)
            sch.set_timesteps = unrounded
        def ref(i, seed, steps, tag = "ref", start = None, cfg = cfg):
            lat = torch.randn((1, 16 if moe or w21 else 48, (n - 1) // 4 + 1, h // (8 if moe or w21 else 16), w // (8 if moe or w21 else 16)), generator = torch.Generator("cpu").manual_seed(seed), dtype = torch.float32); t = time.time()
            marks = []; pipe.vae.to(torch.float32)
            P_ = pipe; kw_ = {}
            if start is not None:
                from PIL import Image
                from diffusers import WanImageToVideoPipeline
                P_ = WanImageToVideoPipeline(tokenizer = pipe.tokenizer, text_encoder = pipe.text_encoder, vae = pipe.vae, scheduler = pipe.scheduler, transformer = pipe.transformer, image_processor = None, image_encoder = None, transformer_2 = None, boundary_ratio = None, expand_timesteps = True); P_.set_progress_bar_config(disable = True); kw_ = {"image": Image.fromarray(start)}
            with (video_dmd.dmd_sampling(P_, tuple(g["dmd"]), seed) if g.get("dmd") else contextlib.nullcontext()): z = P_(**kw_, prompt = VP[i % 100], negative_prompt = g.get("neg", NEG), width = w, height = h, num_frames = n, num_inference_steps = steps, guidance_scale = cfg, latents = lat.to("cuda"), output_type = "latent", callback_on_step_end = lambda p_, k_, t_, c_: (torch.cuda.synchronize(), marks.append(round(time.time() - t, 1)), {})[2]).frames
            print("steps ended at", marks, flush = True); pipe.vae.to(torch.float32); c = pipe.vae.config; shape = (1, c.z_dim, 1, 1, 1); z = z.float(); z = z * torch.tensor(c.latents_std).view(shape).to(z) + torch.tensor(c.latents_mean).view(shape).to(z); t1 = time.time()
            pipe.vae.to(bf)
            with torch.no_grad(): v = pipe.vae.decode(z.to(bf), return_dict = False)[0]
            v = ((v[0].float().permute(1, 2, 3, 0) / 2 + 0.5).clamp(0, 1) * 255).round().byte().cpu().numpy(); print("decode", round(time.time() - t1, 1), "s", flush = True)
            r = {"name": f"{g['model']}_{tag}_{i}", "s": round(time.time() - t, 1), "first_step_s": marks[0], "steps_s": round(marks[-1] - marks[0], 1), "decode_s": round(time.time() - t1, 1), "sigmas": [round(float(x), 3) for x in pipe.scheduler.sigmas], "std": round(float(v.std()), 1), **colour(v)}; R["cells"].append(r); keep(v, r["name"]); note(json.dumps(r)); return v
        for i in g["prompts"]:
            REF[i] = ref(i, 42 + g.get("seed_step", 0) * i, steps, "ref" + g.get("suffix", ""))
            if g.get("long"): REF[("long", i)] = ref(i, 42 + g.get("seed_step", 0) * i, g["long"], "long")
        if g.get("first_order"):
            # The same model, noise and grid with first-order steps and no corrector: that is Euler.
            old = pipe.scheduler; pipe.scheduler = UniPCMultistepScheduler.from_config(old.config, solver_order = 1, disable_corrector = list(range(steps)))
            for i in g["first_order"]:
                try: v = REF[("first", i)] = ref(i, 42 + g.get("seed_step", 0) * i, steps, "first_order"); R["cells"][-1]["lpips"] = round(float(np.mean(lpips_of(v, REF[i]))), 4); note(f"first order {i} LPIPS {R['cells'][-1]['lpips']}")
                except Exception as x: note(f"FAILED first order {i}: {type(x).__name__}: {str(x)[:300]}")
            pipe.scheduler = old
        for name, c in g.get("controls", {}).items():
            # One thing changed at a time on the PyTorch side: solver order, exact step numbers, guidance, the GGUF file.
            old = pipe.scheduler; tr = pipe.transformer
            try:
                pipe.scheduler = UniPCMultistepScheduler.from_config(old.config, solver_order = c.get("order", 2), disable_corrector = list(range(steps)) if c.get("order") == 1 else [])
                if c.get("exact_t"):
                    q_ = pipe.scheduler; set_ = q_.set_timesteps
                    def exact(*a_, **k_): set_(*a_, **k_); q_.timesteps = (q_.sigmas[:-1] * 1000).to(q_.timesteps.device, torch.float32)
                    q_.set_timesteps = exact
                from torch.nn.attention import SDPBackend, sdpa_kernel; how = sdpa_kernel(getattr(SDPBackend, c["sdpa"])) if c.get("sdpa") else contextlib.nullcontext()
                if c.get("gguf"): pipe.transformer = WanTransformer3DModel.from_single_file(str(fetch({"diffusion-model": tuple(c["gguf"])})["diffusion-model"]), quantization_config = GGUFQuantizationConfig(compute_dtype = bf), config = snap, subfolder = "transformer", torch_dtype = bf).to("cuda")
                for i in c.get("prompts", g["prompts"]):
                    with how: v = REF[(name, i)] = ref(i, 42 + g.get("seed_step", 0) * i, steps, name, cfg = c.get("cfg", cfg))
                    if c.get("sdpa"): how = sdpa_kernel(getattr(SDPBackend, c["sdpa"]))
                    R["cells"][-1].update(lpips = round(float(np.mean(lpips_of(v, REF[i]))), 4), t = [round(float(x), 2) for x in pipe.scheduler.timesteps][:5]); note(f"control {name} {i} LPIPS {R['cells'][-1]['lpips']} t {R['cells'][-1]['t']}")
            except Exception: note(f"FAILED control {name}: {traceback.format_exc()[-1500:]}")
            pipe.scheduler = old; pipe.transformer = tr; gc.collect(); torch.cuda.empty_cache()
        for i in g.get("start", []):
            try: REF[("start", i)] = ref(i, 42 + g.get("seed_step", 0) * i, steps, "startref", REF[i][0])
            except Exception as x: note(f"NO start reference {i}: {type(x).__name__}: {str(x)[:300]}")
        for tag, file in g.get("torch_files", {}).items():
            try:
                import video_wan_gguf
                video_wan_gguf._folded = lambda path: True
                q = fetch({"diffusion-model": tuple(file)})["diffusion-model"]; pipe.transformer = None; gc.collect(); torch.cuda.empty_cache()
                pipe.transformer = WanTransformer3DModel.from_single_file(video_wan_gguf.engine_converted_state(str(q)), quantization_config = GGUFQuantizationConfig(compute_dtype = bf), config = snap, subfolder = "transformer", torch_dtype = bf).to("cuda")
                for i in g["torch_prompts"]:
                    v = ref(i, 42 + g.get("seed_step", 0) * i, steps, "torch_" + tag); q_ = lpips_of(v, REF[i]); R["cells"][-1].update(lpips = round(float(np.mean(q_)), 4), worst = max(q_)); note(f"torch {tag} {i} LPIPS {R['cells'][-1]['lpips']}"); sheet([("PyTorch 16-bit", REF[i][::8]), ("PyTorch " + tag, v[::8])], f"torch_{tag}_prompt{i}")
            except Exception: note(f"FAILED torch {tag}: {traceback.format_exc()[-1500:]}")
        del pipe, kw
    gc.collect(); torch.cuda.empty_cache(); server(M, g.get("args", []))
    runs = [(i, "", None, g["arms"]) for i in g["prompts"]] + [(i, "start_", REF[i][0], g["arms"]) for i in g.get("start", [])] + [(i, tag + "_", None, {k: g["arms"][k] for k in g["also_arms"]}) for tag in g.get("also", {}) for i in g["also_prompts"]]
    REFS = REF; now = ""
    for i, pre, first, arms in runs:
        REF = {**REFS, i: REFS.get(("start", i), REFS[i])} if first is not None else REFS
        if pre[:-1] in g.get("also", {}) and pre != now: now = pre; q = g["also"][pre[:-1]]; server({**M, **fetch({k: tuple(v) for k, v in q.items()} if isinstance(q, dict) else {"diffusion-model": tuple(q)})}, g.get("args", []))
        rows = [] if g.get("noref") else [("PyTorch " + ("DMD" if g.get("dmd") else "UniPC"), REF[i])]
        for name, sp in arms.items():
            if name.endswith("_again") and i != g["prompts"][0]: continue
            if mins() > PLAN["budget"]: note(f"NOT RUN, no time: {name} {i}"); continue
            r = {"name": f"{g['model']}_{pre}{name}_{i}"}; R["cells"].append(r)
            try:
                b = {"prompt": VP[i % 100], "negative_prompt": g.get("neg", NEG), "width": w, "height": h, "video_frames": n, "fps": 24, "seed": 42 + g.get("seed_step", 0) * i, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": cfg}, "sample_steps": steps, "flow_shift": shift, **sp}}
                if first is not None:
                    from PIL import Image
                    q = io.BytesIO(); Image.fromarray(first).save(q, "PNG"); b["init_image"] = base64.b64encode(q.getvalue()).decode()
                if moe: b["high_noise_sample_params"] = {"sample_steps": -1, "guidance": {"txt_cfg": cfg}, **{k: v for k, v in sp.items() if k in g.get("high_keys", ["sample_method"])}}; b["moe_boundary"] = 0.875
                j, _, s, log = job("vid_gen", b); v = frames(ask(f"jobs/{j}/media", raw = True)); np.save(W / f"{r['name']}.npy", v); q = lpips_of(v, REF[i]) if v.shape == REF[i].shape else None
                keep(v, r["name"]); r.update(**colour(v)); r.update(s = round(s, 1), frames = len(v), shape = str(v.shape), std = round(float(v.std()), 1), lpips = q and round(float(np.mean(q)), 4), worst = q and max(q), sampling = re.findall(r"sampling[^\n]*completed, taking ([\d.]+)s", log), lines = [l[-200:] for l in log.splitlines() if re.search(r"schedul|sampling using|high noise|sigma|moe", l, re.I)][:14], sharp = round(float(np.abs(np.diff(v[:, :, :, 1].astype(np.int16), axis = 2)).mean()), 2), sharp_ref = round(float(np.abs(np.diff(REF[i][:, :, :, 1].astype(np.int16), axis = 2)).mean()), 2), motion = round(float(np.abs(np.diff(v.astype(np.int16), axis = 0)).mean()), 2), motion_ref = round(float(np.abs(np.diff(REF[i].astype(np.int16), axis = 0)).mean()), 2))
                if ("long", i) in REF: r["lpips_long"] = round(float(np.mean(lpips_of(v, REF[("long", i)]))), 4); r["ref_to_long"] = round(float(np.mean(lpips_of(REF[i], REF[("long", i)]))), 4)
                if first is None:
                    for k in g.get("controls", {}):
                        if (k, i) in REF: r[f"lpips_{k}"] = round(float(np.mean(lpips_of(v, REF[(k, i)]))), 4)
                if ("first", i) in REF: r["lpips_first"] = round(float(np.mean(lpips_of(v, REF[("first", i)]))), 4)
                rows.append((f"{name} {json.dumps(sp)} LPIPS {r['lpips']}", v))
            except Exception as x: r["error"] = f"{type(x).__name__}: {str(x)[:500]}"; (server(M, g.get("args", [])) if SRV and SRV[0].poll() is not None else None)
            note(json.dumps(r))
        at = np.linspace(0, len(REF[i]) - 1, 5).round().astype(int); sheet([(k, [v[z] for z in at if z < len(v)] ) for k, v in rows[:1] + ([("PyTorch, first-order steps", REF[("first", i)])] if ("first", i) in REF else []) + [("PyTorch " + k, REF[(k, i)]) for k in g.get("controls", {}) if (k, i) in REF and first is None] + rows[1:]], f"{g['model']}_{pre}prompt{i}{g.get('suffix', '')}")
BUILT = {}
def engine(patch):
    """One tree: the first patch is built in full, every other one only compiles what it changes."""
    if patch not in BUILT:
        if not BUILT: q = build(patch)
        else:
            B = W / "b"; t = time.time(); c = f"set -euo pipefail; cd f; git checkout -q .; git clean -fdq src; git apply {H}/{patch}.patch; cmake --build build --target sd-server"
            z = subprocess.run(["bash", "-c", c], cwd = B, env = {**ENV, "PATH": f"{B}/v/bin:{B}/sdk/x86_64/bin:" + ENV["PATH"], "VULKAN_SDK": str(B / "sdk/x86_64")}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 3000)
            if z.returncode: raise RuntimeError(z.stdout[-2500:])
            q = B / "f/build/bin/sd-server"; note(f"engine {patch} built in {time.time() - t:.0f} s")
        k = q.parent.parent / f"bin_{patch}"; shutil.copytree(q.parent, k); BUILT[patch] = k / "sd-server"
    return BUILT[patch]
def build(patch = "dump"):
    """The published engine's own source with one patch: dump only writes what goes into the model and what comes out, unipc adds a sampler."""
    B = W / "b"; B.mkdir(exist_ok = True); t = time.time(); V_, SHA = "1.4.328.1", "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"; S = B / "sdk/x86_64"
    REV_ = f"git fetch -q --depth 1 origin {PLAN['rev']}; git checkout -q FETCH_HEAD; " if PLAN.get("rev") else ""
    def sh(c, **e):
        q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = B, env = {**ENV, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 3000)
        if q.returncode: raise RuntimeError(f"rc {q.returncode}: {c[:100]} ... {q.stdout[-2500:]}")
    sh(f"curl -fsSL --retry 5 --retry-all-errors -o s.tar.xz https://sdk.lunarg.com/sdk/download/{V_}/linux/vulkansdk-linux-x86_64-{V_}.tar.xz; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; git clone -q --depth 1 -b master-982-0518b34-u44c0022 https://github.com/unslothai/stable-diffusion.cpp f; cd f; {REV_}git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; git apply {H}/{patch}.patch; cd ..; python3 -m venv v; v/bin/pip install -q ninja cmake")
    sh("cd f; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DSD_VULKAN=ON; cmake --build build --target sd-server", PATH = f"{B}/v/bin:{S}/bin:" + ENV["PATH"], VULKAN_SDK = str(S))
    note(f"engine built in {time.time() - t:.0f} s"); return B / "f/build/bin/sd-server"
def switch(g):
    """One clip per switch of the engine's own kernels, everything else the same."""
    M = fetch({**FILES["wan5"], "diffusion-model": tuple(g["file"])}); w, h, n = g["size"]; FIRST = {}
    for i in g["prompts"]:
        for tag, env in g["envs"].items():
            if mins() > PLAN["budget"]: note(f"NOT RUN, no time: {tag} {i}"); continue
            r = {"name": f"switch_{g['tag']}_{tag}_{i}", "env": env}; R["cells"].append(r)
            try:
                for k in list(ENV):
                    if k.startswith(("SD_", "GGML_")): ENV.pop(k)
                ENV.update(env); server(M, g.get("args", {}).get(tag, []))
                j, _, s, log = job("vid_gen", {"prompt": VP[i], "negative_prompt": g.get("neg", NEG), "width": w, "height": h, "video_frames": n, "fps": 24, "seed": 42 + 7 * i, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": g["cfg"]}, "sample_steps": g["steps"], "flow_shift": 8.0, "sample_method": "euler", "scheduler": "simple"}}); v = frames(ask(f"jobs/{j}/media", raw = True)); keep(v, r["name"]); FIRST.setdefault(i, v)
                r.update(**colour(v), s = round(s, 1), lpips_to_first = round(float(np.mean(lpips_of(v, FIRST[i]))), 4), kernels = [l[:230] for l in SRV[2].read_text("utf-8", "replace").splitlines() if re.search(r"CM1|matrix cores|fp16:", l)][:6])
            except Exception as x: r["error"] = f"{type(x).__name__}: {str(x)[:500]}"
            stop(); note(json.dumps(r))
def ops(g):
    """Single operations of one pass inside the engine: PyTorch computes each one again from the engine's own inputs, in 32 bits."""
    global EXE
    import torch, diffusers
    from diffusers import GGUFQuantizationConfig, WanTransformer3DModel
    w, h, n = g["size"]; EXE = engine("ops"); M = fetch({**FILES["wan5"], "diffusion-model": tuple(g["file"])}); k = g["pass"]; seen = {}; row = lambda name, **q: (R["cells"].append({"name": f"{g['tag']} {name}", **q}), note(json.dumps(R["cells"][-1])))
    import contextlib; from torch.nn.attention import SDPBackend as SB, sdpa_kernel; KERNELS = {"default": None, "flash": SB.FLASH_ATTENTION, "efficient": SB.EFFICIENT_ATTENTION, "math": SB.MATH}; using = lambda b: contextlib.nullcontext() if KERNELS[b] is None else sdpa_kernel(KERNELS[b])
    for turn, extra in ((("plain", {}),) if g.get("plain", 1) else ()) + (("dumped", {"SD_DUMP_PASSES": str(k), "SD_DUMP_BLOCKS": g["attention"], "SD_DUMP_MATMUL_BLOCKS": g["matmul"]}),):
        D = W / "ops"; shutil.rmtree(D, ignore_errors = True); D.mkdir(); ENV.update(SD_DUMP_DIR = str(D), **extra); note(f"disk free {shutil.disk_usage(W).free >> 30} GiB"); server(M)
        _, _, sec, _ = job("vid_gen", {"prompt": VP[8], "negative_prompt": NEG, "width": w, "height": h, "video_frames": n, "fps": 24, "seed": 98, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 5.0}, "sample_steps": g["steps"], "flow_shift": 8.0, "sample_method": "euler", "scheduler": "simple"}}); stop(); seen[turn] = np.fromfile(next(D.glob(f"call{k}-o_*.f32")), np.float32); note(f"{turn} clip {sec:.0f} s")
        for q in ("SD_DUMP_DIR", *extra): ENV.pop(q, None)
    if "plain" in seen: row("pass with the dump against without", rel = float(np.linalg.norm(seen["dumped"] - seen["plain"]) / np.linalg.norm(seen["plain"])))
    L = [json.loads(x) for x in (D / "ops.jsonl").read_text().splitlines()]; cu = lambda x: x.cuda().float()
    def get(t): return torch.from_numpy(np.fromfile(D / t["file"], np.float16 if t["type"] == "f16" else np.float32).reshape([x for x in t["ne"][::-1]]))
    def err(e, p_): e, p_ = e.double(), p_.double(); return {"rel": float(f"{float((e - p_).norm() / p_.norm()):.3e}"), "gain": float(f"{float((e * p_).sum() / (p_ * p_).sum()) - 1:.3e}"), "mean_shift": float(f"{float((e - p_).mean() / p_.std()):.3e}")}
    def cut(x):
        """32 to 16 bits towards zero, for numbers from 0 up."""
        y = x.half(); return (y.view(torch.int16) - (y.float() > x).to(torch.int16)).view(torch.float16).float()
    for m in (x for x in L if x["op"] == "FLASH_ATTN_EXT"):
        try:
            q, K, V = (get(t)[0] for t in m["in"]); o = cu(get(m["out"])[0]).transpose(0, 1); E = {v: torch.empty_like(o) for v in ("exact", "weights in 16 bits", "small weights flushed", "weights cut")}; low = []
            for hd in range(q.shape[0]):
                qh, kh, vh = cu(q[hd]), cu(K[hd % K.shape[0]]), cu(V[hd % V.shape[0]])
                for c in range(0, qh.shape[0], 1024):
                    S = qh[c:c + 1024] @ kh.T * m["scale"]; P_ = (S - S.amax(-1, keepdim = True)).exp(); T_ = P_.sum(-1, keepdim = True); at = (hd, slice(c, c + 1024)); E["exact"][at] = P_ @ vh / T_; half = P_.half().float()
                    E["weights in 16 bits"][at] = half @ vh / T_; fl = torch.where(P_ < 2 ** -14, 0, half); E["small weights flushed"][at] = fl @ vh / T_; E["weights cut"][at] = cut(P_) @ vh / T_; low.append(float((torch.where(P_ < 2 ** -14, P_, 0).sum(-1, keepdim = True) / T_).mean()))
            row(f"attention {m['name'][:40]}", q = m["in"][0]["ne"], k = m["in"][1]["ne"], against_exact = err(o, E["exact"]), share_of_small_weights = round(float(np.mean(low)), 4), largest_q = float(q.abs().max()), largest_k = float(K.abs().max()), emulated = {v: {"to_exact": err(E[v], E["exact"])["rel"], "to_engine": err(o, E[v])["rel"]} for v in list(E)[1:4]})
            for dt in ("float32", "bfloat16", "float16"):
                T3 = [cu(z_).to(getattr(torch, dt))[None] for z_ in (q, K, V)]; res = {}
                for b in KERNELS:
                    try:
                        with using(b), torch.no_grad(): res[b] = err(torch.nn.functional.scaled_dot_product_attention(*T3, scale = m["scale"])[0].float(), E["exact"])
                    except Exception as x_: res[b] = str(x_)[:80]
                row(f"PyTorch's own attention, {m['name'][:40]}, {dt}", keys = m["in"][1]["ne"][1], against_exact = res)
            del E, o
        except Exception: note(f"FAILED attention: {traceback.format_exc()[-900:]}")
    for m in (x for x in L if x["op"] == "MUL_MAT"):
        try:
            if any("file" not in t for t in (m["out"], *m["in"])): row(f"matrix {m['weight']}", skipped = "not contiguous"); continue
            A_, x, o = cu(get(m["in"][0])).squeeze(), cu(get(m["in"][1])).flatten(0, 2), cu(get(m["out"])).flatten(0, 2); e = x @ A_.T; row(f"matrix {m['weight'].split('blocks.')[-1]}", type = m["in"][0]["type"], x = [m["in"][1]["type"], *m["in"][1]["ne"]], largest_x = float(x.abs().max()), against_exact = err(o, e), input_in_16_bits = err(x.half().float() @ A_.T, e)["rel"], weight_in_16_bits = err(x @ A_.half().float().T, e)["rel"])
        except Exception: note(f"FAILED matrix: {traceback.format_exc()[-900:]}")
    X = {}
    for m in L:
        z = re.search(r"wan\.(prelude|blocks\.(\d+))\|(\w+)", m["name"])
        if z: X[z[3] if z[1] == "prelude" else int(z[2])] = m["out"]
    note(f"cuts {[str(q) for q in X]}")
    os.environ.update(HF_ENDPOINT = BASE, HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HOME = str(W / "hf"), HF_HUB_CACHE = str(W / "hf/hub"))
    from huggingface_hub import snapshot_download, constants
    constants.ENDPOINT = BASE; snap = patient(snapshot_download, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", endpoint = BASE, token = False, cache_dir = str(W / "hf/hub"), allow_patterns = ["transformer/config.json", "model_index.json"]); f32 = torch.float32
    net = WanTransformer3DModel.from_single_file(str(M["diffusion-model"]), quantization_config = GGUFQuantizationConfig(compute_dtype = f32), config = snap, subfolder = "transformer", torch_dtype = f32).to("cuda")
    raw = lambda tag: (lambda q: torch.from_numpy(np.fromfile(q, np.float32).reshape([int(x) for x in q.stem[len(tag) + 1:].split("_")][::-1]).copy()))(next(D.glob(tag + "_*.f32")))
    x = raw(f"call{k}-x").reshape(1, 48, (n - 1) // 4 + 1, h // 16, w // 16); t = float(raw(f"call{k}-t").flatten()[0]); c = raw(f"call{k}-c").reshape(1, -1, 4096); o = raw(f"call{k}-o").reshape(x.shape); eng = lambda b: cu(get(X[b])).reshape(1, -1, 3072)
    for own, kernel in ((0, "default"), (1, "default"), (0, "math"), (1, "math")):
        out_ = {}; hooks = []
        for b, bl in enumerate(net.blocks):
            def before(mod, a_, kw, b = b):
                if b == 0: out_["prelude"] = a_[0].detach()
                if own and (b - 1 if b else "x") in X: return ((eng(b - 1 if b else "x"), *a_[1:]), kw)
            hooks += [bl.register_forward_pre_hook(before, with_kwargs = True), bl.register_forward_hook(lambda mod, a_, r_, b = b: out_.__setitem__(b, err(eng(b), r_)) if b in X else None)]
        s_ = x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2)
        with torch.no_grad(), using(kernel): y = net(hidden_states = x.cuda().float(), timestep = torch.full((1, s_), t, device = "cuda", dtype = f32), encoder_hidden_states = c.cuda().float(), return_dict = False)[0].float().cpu()
        for q in hooks: q.remove()
        if not own and "x" in X: row("patch embedding", **err(eng("x"), out_["prelude"]))
        row(("each block from the engine's own input" if own else "blocks one after the other") + f", PyTorch attention {kernel}", blocks = {str(b): [v["rel"], v["gain"], v["mean_shift"]] for b, v in out_.items() if b != "prelude"}, output = err(o, y))
    if g.get("cpu_blocks"):
        # The processor as judge: the same block, the same real inputs, 32 bits, plain attention.
        kept = {}; hooks = [net.blocks[b].register_forward_pre_hook(lambda mod, a_, kw, b = b: (kept.__setitem__(b, (tuple(eng(b - 1 if b else "x") if n_ == 0 else z_ for n_, z_ in enumerate(a_)), kw)), None)[1], with_kwargs = True) for b in g["cpu_blocks"]]
        with torch.no_grad(): net(hidden_states = x.cuda().float(), timestep = torch.full((1, s_), t, device = "cuda", dtype = f32), encoder_hidden_states = c.cuda().float(), return_dict = False)
        for q in hooks: q.remove()
        def there(z_, d): return tuple(there(y_, d) for y_ in z_) if isinstance(z_, (tuple, list)) else {y_: there(v_, d) for y_, v_ in z_.items()} if isinstance(z_, dict) else z_.to(d) if torch.is_tensor(z_) else z_
        def parts(b, kernel, d):
            bl = net.blocks[b]; got = {}; hk = [m_.register_forward_hook(lambda mod, a_, r_, n_ = n_: got.setdefault(n_, r_[0] if isinstance(r_, tuple) else r_)) for n_, m_ in bl.named_modules() if n_ and n_ in ("norm1", "attn1", "attn1.to_q", "attn1.to_v", "attn1.norm_q", "attn1.norm_k", "norm2", "attn2", "attn2.to_q", "norm3", "ffn")]; a_, kw = kept[b]
            with torch.no_grad(), using(kernel): got["block"] = bl(*there(a_, d), **there(kw, d))
            for q in hk: q.remove()
            return {n_: v_.detach().float().cpu() for n_, v_ in got.items()}
        for b in g["cpu_blocks"]:
            try:
                card = {v: parts(b, v, "cuda") for v in ("default", "math")}; net.blocks[b].to("cpu"); t0 = time.time(); judge = parts(b, "math", "cpu"); again = parts(b, "default", "cpu"); net.blocks[b].to("cuda")
                row(f"block {b}, the processor as judge ({time.time() - t0:.0f} s)", engine = err(eng(b).cpu(), judge["block"]), processor_other_attention = err(again["block"], judge["block"]), **{f"card_{v}": {n_: err(z_, judge[n_]) for n_, z_ in q.items()} for v, q in card.items()})
            except Exception: note(f"FAILED judge: {traceback.format_exc()[-1500:]}")
    del net; gc.collect(); torch.cuda.empty_cache(); shutil.rmtree(D, ignore_errors = True)
def nodes(g):
    """Every operation of one block in the engine against PyTorch from the operation's own inputs; blocks 0 and 15 with one engine switch at a time and at growing sizes."""
    global EXE
    import torch
    from diffusers import GGUFQuantizationConfig, WanTransformer3DModel
    EXE = engine(g.get("patch", "nodes")); M = fetch({**FILES["wan5"], "diffusion-model": tuple(g["file"])}); D = W / "nodes"; row = lambda name, **q: (R["cells"].append({"name": name, **q}), note(json.dumps(R["cells"][-1])))
    os.environ.update(HF_ENDPOINT = BASE, HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HOME = str(W / "hf"), HF_HUB_CACHE = str(W / "hf/hub"))
    from huggingface_hub import snapshot_download, constants
    constants.ENDPOINT = BASE; snap = patient(snapshot_download, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", endpoint = BASE, token = False, cache_dir = str(W / "hf/hub"), allow_patterns = ["transformer/config.json", "model_index.json"]); f32 = torch.float32
    net = WanTransformer3DModel.from_single_file(str(M["diffusion-model"]), quantization_config = GGUFQuantizationConfig(compute_dtype = f32), config = snap, subfolder = "transformer", torch_dtype = f32); net.blocks = torch.nn.ModuleList([net.blocks[b] for b in (0, 1, 15)]); net.to("cuda")
    def run(size, env, args = (), nodes_of = None):
        w, h, n = size; shutil.rmtree(D, ignore_errors = True); D.mkdir(); e_ = {"SD_DUMP_DIR": str(D), "SD_DUMP_PASSES": "2", **({"SD_DUMP_NODES_BLOCKS": nodes_of} if nodes_of else {}), **env}; ENV.update(e_)
        try:
            server(M, args); _, _, sec, log = job("vid_gen", {"prompt": VP[8], "negative_prompt": NEG, "width": w, "height": h, "video_frames": n, "fps": 24, "seed": 98, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 5.0}, "sample_steps": 2, "flow_shift": 8.0, "sample_method": "euler", "scheduler": "simple"}})
        finally:
            stop()
            for q in e_: ENV.pop(q, None)
        return [json.loads(x) for x in (D / "ops.jsonl").read_text().splitlines()], sec
    def get(t):
        """The tensor with PyTorch's order of dimensions, strided inputs included."""
        size = 2 if t["type"] == "f16" else 4; a_ = torch.from_numpy(np.fromfile(D / t["file"], np.float16 if size == 2 else np.float32)).cuda()
        return a_.reshape(t["ne"][::-1]).float() if t["contiguous"] else torch.as_strided(a_, t["ne"][::-1], [b // size for b in t["nb"][::-1]]).float()
    def err(e, p_): e, p_ = e.double(), p_.double(); return [float(f"{float((e - p_).norm() / p_.norm()):.2e}"), float(f"{float((e * p_).sum() / (p_ * p_).sum()) - 1:.2e}")]
    raw = lambda tag: (lambda q: torch.from_numpy(np.fromfile(q, np.float32).reshape([int(x) for x in q.stem[len(tag) + 1:].split("_")][::-1]).copy()))(next(D.glob(tag + "_*.f32")))
    def blocks(L, size):
        w, h, n = size; X = {}
        for m in L:
            z = re.search(r"wan\.(prelude|blocks\.(\d+))\|(\w+)", m["name"])
            if z: X[z[3] if z[1] == "prelude" else int(z[2])] = m["out"]
        x = raw("call2-x").reshape(1, 48, (n - 1) // 4 + 1, h // 16, w // 16); t = float(raw("call2-t").flatten()[0]); c = raw("call2-c").reshape(1, -1, 4096); s_ = x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2); eng = lambda b: get(X[b]).reshape(1, -1, 3072); res = {"tokens": s_, "frames": n}; hooks = []
        def signal(mod, a_):
            f_ = x.shape[2]; per = s_ // f_
            if "e0" in X: res["step signal"] = err(get(X["e0"]).reshape(f_, 6, 3072), a_[2][0, ::per].reshape(f_, 6, 3072).float())
            if "context" in X: res["text"] = err(get(X["context"]).reshape(1, -1, 3072), a_[1].float())
        hooks.append(net.blocks[0].register_forward_pre_hook(signal))
        for at, b in enumerate((0, 1, 15)): hooks += [net.blocks[at].register_forward_pre_hook(lambda mod, a_, b = b: (eng(b - 1 if b else "x"), *a_[1:])), net.blocks[at].register_forward_hook(lambda mod, a_, r_, b = b: res.__setitem__(f"block {b}", err(eng(b), r_)))]
        with torch.no_grad(): net(hidden_states = x.cuda().float(), timestep = torch.full((1, s_), t, device = "cuda", dtype = f32), encoder_hidden_states = c.cuda().float(), return_dict = False)
        for q in hooks: q.remove()
        return res, eng
    for name, (env, args) in g["switches"].items():
        try: L, sec = run(g["full"], env, args); row(f"{g.get('patch', 'nodes')}, switch {name}", s = round(sec), **blocks(L, g["full"])[0])
        except Exception as x: row(f"switch {name}", failed = f"{type(x).__name__}: {str(x)[-300:]}")
    for size in g["sizes"]:
        try: L, sec = run(size, {}); row(f"{g.get('patch', 'nodes')}, size {size}", **blocks(L, size)[0])
        except Exception as x: row(f"size {size}", failed = f"{type(x).__name__}: {str(x)[-300:]}")
    if not g.get("operations", 1): shutil.rmtree(D, ignore_errors = True); return
    L, _ = run(g["full"], {}); _, eng = blocks(L, g["full"]); before = eng(1).clone()
    L, _ = run(g["full"], {}, (), "1"); res, eng = blocks(L, g["full"]); row("block 1 with every operation read out", against_the_fused_run = err(eng(1), before), **res)
    for m in L:
        if "wan." in m["name"] or not m["in"]: continue
        try:
            o = get(m["out"]); I = [get(q) if "file" in q else None for q in m["in"]]; op = m["op"]; e = None
            if op == "MUL_MAT": e = I[1] @ I[0].transpose(-1, -2)
            elif op == "ADD": e = I[0] + I[1]
            elif op == "SUB": e = I[0] - I[1]
            elif op == "MUL": e = I[0] * I[1]
            elif op == "SCALE": e = I[0] * m["scale"] + m["bias"]
            elif op in ("CONT", "CPY", "DUP"): e = I[0].reshape(o.shape)
            elif op == "NORM": z = I[0] - I[0].mean(-1, keepdim = True); e = z / (z.pow(2).mean(-1, keepdim = True) + m["scale"]).sqrt()
            elif op == "RMS_NORM": e = I[0] / (I[0].pow(2).mean(-1, keepdim = True) + m["scale"]).sqrt()
            elif op == "UNARY" and "GELU" in m["desc"].upper(): e = torch.nn.functional.gelu(I[0], approximate = "tanh")
            elif op == "UNARY" and "SILU" in m["desc"].upper(): e = torch.nn.functional.silu(I[0])
            elif op == "FLASH_ATTN_EXT": e = (torch.nn.functional.scaled_dot_product_attention(*I[:3], scale = m["scale"]) if I[0].dim() == 4 else None).transpose(1, 2)
            elif len(I) > 1 and m["in"][1]["ne"][:2] == [2, 2]:
                q, pe = I[0][0], I[1]; q = q.transpose(0, 1); u, v = q[..., 0::2], q[..., 1::2]; e = torch.stack((u * pe[None, :, :, 0, 0] + v * pe[None, :, :, 0, 1], u * pe[None, :, :, 1, 0] + v * pe[None, :, :, 1, 1]), -1).flatten(-2)
            row(f"operation {op} {m['desc'][:30]} {m['name'][:30]}", types = [m["out"]["type"]] + [q.get("type") for q in m["in"]], ne = m["out"]["ne"], ne_in = [q.get("ne") for q in m["in"]], against_exact = None if e is None else err(o.reshape(-1), e.reshape(-1)), largest_in = float(I[0].abs().max()))
        except Exception as x: row(f"operation {m['op']} {m['name'][:30]}", failed = f"{type(x).__name__}: {str(x)[-200:]}", ne = m["out"].get("ne"))
    shutil.rmtree(D, ignore_errors = True)
def tests(g):
    """The fork's own tests against this build, on this card."""
    engine(g["patch"]); F = W / "b/f"; S = W / "b/sdk/x86_64"
    for t in g["tests"]:
        c = f"""set -euo pipefail; cd {F}; A=$(find build -name '*.a' | sort | tr '\\n' ' '); g++ -O2 -std=c++17 -DGGML_MAX_NAME=160 -Isrc -Isrc/core -Iinclude -Ithirdparty -Iggml/include scripts/unsloth/{t}.cpp -Wl,--start-group $A -Wl,--end-group -L{S}/lib -lvulkan -lgomp -lpthread -ldl -o {t}; LD_LIBRARY_PATH={S}/lib ./{t}"""
        q = subprocess.run(["bash", "-c", c], cwd = W / "b", env = ENV, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 1500); L = [l[7:] for l in q.stdout.splitlines() if l.startswith("RESULT")]
        R["cells"].append({"name": t, "rc": q.returncode, "lines": L, **({} if L and not q.returncode else {"error": q.stdout[-1500:]})}); note(f"{t}: rc {q.returncode}")
        for l in L: note(l)
def dev(g):
    """The fork's own test of step number rows before and after the repair, and the three ways to send them, on this card."""
    engine(g.get("patch", "rows")); fetch({}); B = W / "b"; F = B / "f"; S = B / "sdk/x86_64"
    c = f"""set -euo pipefail; cd {F}; cp -r src before; sed -i 's/e      = ggml_reshape_3d(ctx->ggml_ctx, e, e->ne\\[0\\], 1, e->ne\\[1\\]);/;/' before/model/diffusion/wan.hpp
test "$(diff -r src before | grep -c '^>')" = 1; A=$(find build -name '*.a' | sort | tr '\\n' ' ')
cc() {{ g++ -O2 -std=c++17 -DGGML_MAX_NAME=160 -I$1 -I$1/core -Iinclude -Ithirdparty -Iggml/include $2 -Wl,--start-group $A -Wl,--end-group -L{S}/lib -lvulkan -lgomp -lpthread -ldl -o $3; }}
cc src scripts/unsloth/test-step-number-rows.cpp after_test; cc before scripts/unsloth/test-step-number-rows.cpp before_test; cc src {H}/step-rows-arms.cpp arms; {sys.executable} {H}/weights.py weights"""
    q = subprocess.run(["bash", "-c", c], cwd = B, env = {**ENV, "HF_ENDPOINT": BASE}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 1500)
    if q.returncode: raise RuntimeError(f"rc {q.returncode}: {q.stdout[-2500:]}")
    for name, exe, args in (("before", "before_test", []), ("after", "after_test", []), ("arms", "arms", ["weights"])):
        q = subprocess.run([f"./{exe}", *args], cwd = F, env = {**ENV, "LD_LIBRARY_PATH": f"{S}/lib"}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 1500); L = [l[7:] for l in q.stdout.splitlines() if l.startswith("RESULT")]
        R["cells"].append({"name": f"dev {name}", "rc": q.returncode, "lines": L, **({} if L else {"error": q.stdout[-1500:]})}); note(f"dev {name}: rc {q.returncode}")
        for l in L: note(l)
def sweep(g):
    for setting in ("0", "1"):
        q = subprocess.run([sys.executable, str(H / "sweep.py"), json.dumps(g)], env = {**ENV, "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL": setting}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 2400)
        for l in q.stdout.splitlines():
            if l.startswith("ROW "): R["cells"].append({"name": f"sweep, experimental {setting}", **json.loads(l[4:])}); note(json.dumps(R["cells"][-1]))
        if q.returncode: note(f"FAILED sweep {setting}: rc {q.returncode} {q.stdout[-900:]}")
def names(g):
    """What the published engine and the patched one say to the new sampler's name: the list, a small clip, the command line."""
    global EXE
    new = engine(g["patch"]); M = fetch(FILES["wan5"])
    for tag, exe in (("published", None), ("patched", new)):
        r = {"name": f"names_{tag}"}; R["cells"].append(r); EXE = exe; server(M); c = ask("capabilities"); r["listed"] = "unipc" in c.get("samplers", [])
        for name in ("unipc", "euler"):
            j, _, s, log = job("vid_gen", {"prompt": VP[8], "negative_prompt": "", "width": 480, "height": 288, "video_frames": 9, "seed": 42, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 5.0}, "sample_steps": 4, "flow_shift": 8.0, "sample_method": name, "scheduler": "simple"}})
            r[name] = {"sha": hashlib.sha256(frames(ask(f"jobs/{j}/media", raw = True)).tobytes()).hexdigest()[:12], "log": re.findall(r"sampling using [^\n]*", log)[:2], "warned": [l[-160:] for l in log.splitlines() if "unipc" in l.lower()][:3]}
        stop(); cli = (exe or W / "engine" / "sd-cli").parent / "sd-cli"
        if cli.exists(): q = subprocess.run([str(cli), "-M", "vid_gen", "--diffusion-model", str(M["diffusion-model"]), "-p", "x", "--sampling-method", "unipc", "--steps", "0"], capture_output = True, text = True, timeout = 300, env = {**ENV, "LD_LIBRARY_PATH": str(cli.parent)}); r["cli"] = [q.returncode, [l[:200] for l in (q.stdout + q.stderr).splitlines() if re.search("invalid|unknown|error", l, re.I)][:3]]
        note(json.dumps(r))
    EXE = new
def forward(g):
    """The model itself: the engine writes its inputs and outputs, PyTorch computes from the same inputs."""
    global EXE
    import torch, diffusers
    from diffusers import AutoencoderKLWan, WanPipeline
    w, h, n = g["size"]; steps, cfg, i = g["steps"], g["cfg"], g["prompt"]; seed = 42 + g["seed_step"] * i; D = W / "dump"; shutil.rmtree(D, ignore_errors = True); D.mkdir(); EXE = engine("dump"); M = fetch({**FILES["wan5"], "diffusion-model": tuple(g["file"])})
    ENV["SD_DUMP_DIR"] = str(D); server(M)
    j, _, s, log = job("vid_gen", {"prompt": VP[i], "negative_prompt": NEG, "width": w, "height": h, "video_frames": n, "fps": 24, "seed": seed, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": cfg}, "sample_steps": steps, "flow_shift": 8.0, "sample_method": "euler", "scheduler": "simple"}}); clip = frames(ask(f"jobs/{j}/media", raw = True)); keep(clip, "engine" + g.get("tag", "")); stop(); ENV.pop("SD_DUMP_DIR", None); note(f"engine clip {s:.0f} s {colour(clip)}, {len(list(D.glob('*.f32')))} files")
    def load(tag):
        q = next(D.glob(tag + "_*.f32")); return torch.from_numpy(np.fromfile(q, np.float32).reshape([int(x) for x in q.stem[len(tag) + 1:].split("_")][::-1]).copy())
    os.environ.update(HF_ENDPOINT = BASE, HF_HUB_DISABLE_XET = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1", HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HOME = str(W / "hf"), HF_HUB_CACHE = str(W / "hf/hub"))
    from huggingface_hub import snapshot_download, constants
    constants.ENDPOINT = BASE; snap = patient(snapshot_download, "Wan-AI/Wan2.2-TI2V-5B-Diffusers", endpoint = BASE, token = False, cache_dir = str(W / "hf/hub"), allow_patterns = ["*.json", "tokenizer/*", "text_encoder/*", "vae/*", "transformer/*"]); bf = torch.bfloat16
    pipe = WanPipeline.from_pretrained(snap, vae = AutoencoderKLWan.from_pretrained(snap, subfolder = "vae", torch_dtype = torch.float32), torch_dtype = bf).to("cuda"); pipe.vae.enable_tiling(); note(f"PyTorch {torch.__version__} diffusers {diffusers.__version__}")
    rel = lambda e, p_: round(float((e - p_).norm() / p_.norm()), 5)
    def row(name, **k): r = {"name": name, **k}; R["cells"].append(r); note(json.dumps(r))
    x0 = load("call0-x").reshape(1, 48, (n - 1) // 4 + 1, h // 16, w // 16); lat = torch.randn(x0.shape, generator = torch.Generator("cpu").manual_seed(seed), dtype = torch.float32)
    row("start noise", rel = rel(x0, lat), std = [round(float(x0.std()), 5), round(float(lat.std()), 5)])
    with torch.no_grad(): own = [e.float().cpu() for e in pipe.encode_prompt(VP[i], NEG, True, max_sequence_length = 512, device = "cuda")]
    for k, tag in enumerate(("prompt", "negative")):
        c = load(f"call{k}-c").reshape(1, -1, 4096); o = own[k]; m = min(c.shape[1], o.shape[1]); used = int((o[0].abs().sum(-1) > 0).sum()); row(f"text encoder, {tag}", shape = [list(c.shape), list(o.shape)], used_tokens = [int((c[0].abs().sum(-1) > 0).sum()), used], rel = rel(c[:, :m], o[:, :m]), per_token = [rel(c[0, z], o[0, z]) for z in range(used)], norm = [round(float(c.norm()), 3), round(float(o.norm()), 3)])
    std = torch.tensor(pipe.vae.config.latents_std).view(1, -1, 1, 1, 1); mean = torch.tensor(pipe.vae.config.latents_mean).view(1, -1, 1, 1, 1)
    def pic(z, dt = torch.bfloat16):
        pipe.vae.to(dt)
        with torch.no_grad(): v = pipe.vae.decode((z * std + mean).to("cuda", dt), return_dict = False)[0]
        return ((v[0].float().permute(1, 2, 3, 0) / 2 + 0.5).clamp(0, 1) * 255).round().byte().cpu().numpy()
    def net(x, t, c, dt):
        s_ = x.shape[2] * (x.shape[3] // 2) * (x.shape[4] // 2)
        with torch.no_grad(): return pipe.transformer(hidden_states = x.to("cuda", dt), timestep = torch.full((1, s_), t, device = "cuda", dtype = torch.float32), encoder_hidden_states = c.to("cuda", dt), return_dict = False)[0].float().cpu()
    from diffusers import UniPCMultistepScheduler
    q_ = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift = 8.0); q_.set_timesteps(steps); WHOLE = [float(x) for x in q_.timesteps]; EXACT = [float(load(f"call{2 * k}-t").flatten()[0]) for k in range(steps)]
    row("step numbers", engine = [round(x, 2) for x in EXACT], pytorch = WHOLE)
    def shown(name, z):
        v = pic(z); keep(v, "loop_" + re.sub(r"[^a-z0-9]+", "_", name)); row("whole clip in PyTorch, " + name, **colour(v), engine = colour(clip), lpips_to_engine = round(float(np.mean(lpips_of(v, clip))), 4))
    def loop(name, ts, dt, text = None):
        """The whole clip in PyTorch with first-order steps, on the engine's own grid."""
        t0 = time.time(); x = lat.clone(); sg = [x_ / 1000 for x_ in EXACT] + [0.0]; own_ = text or own
        for k in range(steps):
            c_, u_ = net(x, ts[k], own_[0], dt), net(x, ts[k], own_[1], dt); x = x + (sg[k + 1] - sg[k]) * (u_ + cfg * (c_ - u_))
        np.save(ART / ("latent_" + re.sub(r"[^a-z0-9]+", "_", name) + ".npy"), x.numpy().astype(np.float16)); shown(name, x); note(f"loop {name} {time.time() - t0:.0f} s, latent mean {float(x.mean()):.4f} std {float(x.std()):.4f}")
    G = {}
    def one(k, name, whole, dt, mine):
        x = load(f"call{2 * k}-x").reshape(x0.shape); t = float(load(f"call{2 * k}-t").flatten()[0]); O = [net(x, WHOLE[k] if whole else t, own[z] if mine else load(f"call{2 * k + z}-c").reshape(1, -1, 4096), dt) for z in (0, 1)]; G[(k, name)] = (x, t, *O, O[1] + cfg * (O[0] - O[1])); return O
    for k in g["at"]:
        x = load(f"call{2 * k}-x").reshape(x0.shape); t = float(load(f"call{2 * k}-t").flatten()[0]); O = [load(f"call{2 * k + z}-o").reshape(x0.shape) for z in (0, 1)]; G[(k, "engine")] = (x, t, *O, O[1] + cfg * (O[0] - O[1])); row(f"step {k + 1} input", t = t, t_values = len(set(load(f"call{2 * k}-t").flatten().tolist())), same_input_for_both = bool((x == load(f"call{2 * k + 1}-x").reshape(x0.shape)).all()))
        for name, whole, mine in (("exact", 0, 0), ("whole", 1, 0), ("exact, PyTorch's text", 0, 1), ("whole, PyTorch's text", 1, 1)): one(k, name, whole, bf, mine)
    if g.get("text_loops"):
        loop("bf16, exact", EXACT, bf); loop("bf16, exact, the engine's text", EXACT, bf, [load(f"call{z}-c").reshape(1, -1, 4096) for z in (0, 1)])
    if g.get("loops"): loop("bf16, exact", EXACT, bf); loop("bf16, whole", WHOLE, bf); pipe.transformer.to(torch.float16); loop("fp16, exact", EXACT, torch.float16); pipe.transformer.to(bf)
    try:
        pipe.transformer.to(torch.float32)
        for k in g["at"][:g.get("fp32", 4)]:
            for name, whole in (("exact 32-bit", 0),): one(k, name, whole, torch.float32, 0)
    except Exception: note(f"FAILED 32-bit: {traceback.format_exc()[-1200:]}")
    held = pipe.transformer; pipe.text_encoder = None; gc.collect(); torch.cuda.empty_cache()
    for k in g["at"]:
        names = [b for a_, b in G if a_ == k]; base = "exact 32-bit" if (k, "exact 32-bit") in G else "exact"
        for name in names:
            x, t, c_, u_, q = G[(k, name)]; B_ = G[(k, base)]; ch = (q - B_[4]).mean((0, 2, 3, 4)); z = x[:, :, :g.get("pic", 3)] - t / 1000 * q[:, :, :g.get("pic", 3)]
            try: col = colour(pic(z))
            except Exception as e_: col = {"error": str(e_)[:200]}
            row(f"step {k + 1}: {name}", against = base, rel_prompt = rel(c_, B_[2]), rel_negative = rel(u_, B_[3]), rel_guided = rel(q, B_[4]), rel_difference = rel(c_ - u_, B_[2] - B_[3]), channel_mean_shift = round(float(ch.norm() / B_[4].mean((0, 2, 3, 4)).norm()), 4), predicted_picture = col)
    z = load("latent").reshape(x0.shape); v = pic(z); keep(v, "engine_latent_pytorch_decoder"); v32 = pic(z, torch.float32) if g.get("dec32") else None
    row("decoder, the engine's last latent", engine = colour(clip), pytorch = colour(v), **({"pytorch 32-bit": colour(v32)} if v32 is not None else {}), lpips = round(float(np.mean(lpips_of(clip, v))), 5), mean_pixel_difference = round(float(np.abs(clip.astype(np.int16) - v.astype(np.int16)).mean()), 3), shape = [list(clip.shape), list(v.shape)])
    if g.get("loop32"): pipe.transformer = held.to(torch.float32); loop("32-bit, exact", EXACT, torch.float32)
def other(g):
    word = base64.b64decode(g["word"]).decode()
    def sweep():
        for f in out.parent.rglob("*"):
            if f.is_file() and f.stat().st_size < 50 << 20 and re.search(word.encode(), f.read_bytes(), re.I):
                print("SWEEP: a name was taken out of one file", flush = True); b_ = re.sub(word.encode(), b"bline", f.read_bytes(), flags = re.I)
                with open(f, "r+b") as h_: h_.write(b_); h_.truncate()
    import atexit
    atexit.register(sweep)
    try: other_(g)
    except BaseException: raise RuntimeError(re.sub(word, "bline", traceback.format_exc()[-2500:], flags = re.I)) from None
def other_(g):
    """The same prompts, noise and size in a second PyTorch program with its own sampler and its first-order one."""
    import hubpin, importlib.util, torch
    hubpin.say = lambda m: None
    word = base64.b64decode(g["word"]).decode(); real = lambda x: x.replace("Bline", word).replace("bline", word.lower()); hide = lambda x: re.sub(word, "bline", x, flags = re.I); D = W / "o"; D.mkdir(exist_ok = True); O = W / "oc"; O.mkdir(exist_ok = True); T_ = W / "osite"
    def sh(c):
        q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = D, env = ENV, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 2400)
        if q.returncode: raise RuntimeError(hide(f"rc {q.returncode}: {q.stdout[-1800:]}"))
        return q.stdout
    sh(f"git init -q; git remote add origin https://github.com/{real('Bline-Org/BlineUI')}; git fetch -q --depth 1 origin {g['rev']}; git checkout -q FETCH_HEAD")
    skip = re.compile(r"^(torch|torchvision|torchaudio|numpy|kornia|spandrel|PyOpenGL|" + word.lower() + r"(ui-|-angle))\b|^" + word.lower() + r"ui-", re.I); need = [l.strip() for l in (D / "requirements.txt").read_text().splitlines() if l.strip() and not l.startswith("#") and not skip.match(l.strip()) and l.strip() != word.lower() + "-angle" and not importlib.util.find_spec({"pyyaml": "yaml", "Pillow": "PIL"}.get(m_ := re.split(r"[<>=~ ]", l.strip())[0], m_.replace("-", "_").lower()))]; (W / "oreq.txt").write_text("\n".join(need) + "\nnumpy\ntorchsde\ntrampoline\n")
    t = time.time(); q = subprocess.run(["bash", "-c", f"{sys.executable} -m pip -q install --no-deps --target {T_} -r {W}/oreq.txt mako typing_extensions annotated-types pydantic-core typing-inspection python-dotenv multidict propcache frozenlist aiosignal attrs aiohappyeyeballs idna || uv pip install -q --no-deps --python {sys.executable} --target {T_} -r {W}/oreq.txt mako typing_extensions annotated-types pydantic-core typing-inspection python-dotenv multidict propcache frozenlist aiosignal attrs aiohappyeyeballs idna"], env = ENV, capture_output = True, text = True); note(hide(f"second program ready in {time.time() - t:.0f} s, install rc {q.returncode} {q.stderr[-400:] if q.returncode else ''}"))
    R_ = real("Bline-Org/Wan_2.2_BlineUI_Repackaged"); F = fetch({k: (R_, "split_files/" + v) for k, v in {"dit": "diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", "te": "text_encoders/" + g["te"], "vae": "vae/wan2.2_vae.safetensors"}.items()})
    (D / "run_other.py").write_text(real((H / "other.txt").read_text())); J = {**{k: str(v) for k, v in F.items()}, "out": str(O), "size": g["size"], "steps": g["steps"], "cfg": g["cfg"], "arms": [[*x, {}][:4] for x in g["arms"]], "until": T0 + 60 * PLAN["budget"], "prompts": [[i, 42 + g["seed_step"] * i] for i in g["prompts"]], "texts": {**{str(i): VP[i % 100] for i in g["prompts"]}, "neg": g.get("neg", NEG), **g.get("negs", {})}}
    q = subprocess.Popen([sys.executable, "-u", "run_other.py", json.dumps(J)], cwd = D, env = {**ENV, "PYTHONPATH": str(T_)}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace"); tail = []
    for l in q.stdout:
        l = hide(l.rstrip()); tail = (tail + [l])[-40:]
        if l.startswith(("TEXT", "MODEL", "ENDED", "NO TIME")): note(l)
        if l.startswith("CLIP "):
            c = json.loads(l[5:]); f = O / f"{c['arm']}_{c['i']}.npy"; v = np.load(f); r = {"name": f"wan5_{c['arm']}_{c['i']}", **c, "std": round(float(v.std()), 1), **colour(v), "sharp": round(float(np.abs(np.diff(v[:, :, :, 1].astype(np.int16), axis = 2)).mean()), 2), "motion": round(float(np.abs(np.diff(v.astype(np.int16), axis = 0)).mean()), 2)}
            z = O / f"{g['arms'][0][0]}_{c['i']}.npy"
            if z != f and z.exists(): r["lpips_to_" + g["arms"][0][0]] = round(float(np.mean(lpips_of(v, np.load(z)))), 4)
            R["cells"].append(r); keep(v, r["name"]); note(json.dumps(r))
    if q.wait(): raise RuntimeError("second program ended: " + "\n".join(tail)[-2500:])
def pictures(g):
    n = {"klein4": 4, "klein9": 8}[g["model"]]; M = fetch(FILES[g["model"]]); PIC = {}; px = g.get("px", 1024); T_ = g.get("texts", IP)
    for enc in g["encoders"]:
        f = {**M, **fetch({"llm": Q3(n, enc.split("#")[0])})}; server(f, ["--vae-format", "flux2"])
        for i in g["prompts"]:
            if mins() > PLAN["budget"]: note(f"NOT RUN, no time: {enc} {i}"); continue
            r = {"name": f"{g['model']}_{enc}_{i}"}; R["cells"].append(r)
            try:
                from PIL import Image
                _, k, s, log = job("img_gen", {"prompt": T_[i % len(T_)], "width": px, "height": px, "seed": 42 + i, "batch_count": 1, "output_format": "png", "sample_params": {"guidance": {"txt_cfg": 1.0}, "sample_steps": 4, "sample_method": "euler"}})
                v = np.asarray(Image.open(io.BytesIO(base64.b64decode(k["result"]["images"][0]["b64_json"]))).convert("RGB")); PIC[(enc, i)] = v; r.update(s = round(s, 1), std = round(float(v.std()), 1), sha = hashlib.sha256(v.tobytes()).hexdigest()[:12], prompt_s = re.findall(r"get_learned_condition completed, taking ([\d.]+)s", log), where = [l[-170:] for l in log.splitlines() if re.search(r"Conditioner|params mem|Vulkan0", l)][:3])
                z = PIC.get((g["encoders"][0], i))
                if z is not None and z is not v: r["lpips"] = lpips_of(v[None], z[None])[0]
            except Exception as x: r["error"] = f"{type(x).__name__}: {str(x)[:400]}"
            note(json.dumps(r))
        L = [c["lpips"] for c in R["cells"] if c["name"].startswith(f"{g['model']}_{enc}_") and c.get("lpips") is not None]
        if L: note(f"SUM {g['model']} {enc} against {g['encoders'][0]}: LPIPS mean {np.mean(L):.4f} median {np.median(L):.4f} worst {max(L):.4f} n={len(L)}")
    E = [e for e in g["encoders"] if all((e, i) in PIC for i in g["prompts"])]
    for c in range(0, len(g["prompts"]), 4): sheet([(f"prompts {g['prompts'][c:c + 4]} encoder {e}", [PIC[(e, i)] for i in g["prompts"][c:c + 4]]) for e in E], f"{g['model']}_sheet{c // 4}", 512)
def unpack(zip_, folder):
    z = W / "engine.zip"; subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(z), zip_[0]], check = True); assert hashlib.sha256(z.read_bytes()).hexdigest() == zip_[1], "wrong sha256"
    with zipfile.ZipFile(z) as f:
        for i in f.infolist():
            if not i.is_dir(): q = W / folder / Path(i.filename).name; q.parent.mkdir(exist_ok = True); q.write_bytes(f.read(i)); q.chmod(0o755)
def pins(g):
    """Two published engines: the same pictures, the same clips, what each lists as samplers."""
    from PIL import Image
    global EXE
    unpack(g["old"], "engine_old"); w, h, n = g["size"]; KEEP = {}
    for turn, tag in enumerate(g["order"]):
        EXE = W / ("engine_old" if tag == "old" else "engine") / "sd-server"; server({**fetch(FILES["klein4"]), **fetch({"llm": Q3(4, "Q4_K_M")})}, ["--vae-format", "flux2"])
        for i in g["pictures"]:
            r = {"name": f"klein4_{tag}{turn}_{i}"}; R["cells"].append(r)
            _, k, s, log = job("img_gen", {"prompt": IP[i], "width": 1024, "height": 1024, "seed": 42 + i, "batch_count": 1, "output_format": "png", "sample_params": {"guidance": {"txt_cfg": 1.0}, "sample_steps": 4, "sample_method": "euler"}})
            v = np.asarray(Image.open(io.BytesIO(base64.b64decode(k["result"]["images"][0]["b64_json"]))).convert("RGB")); z = KEEP.setdefault(i, v); d = np.abs(v.astype(np.int16) - z); r.update(s = round(s, 1), std = round(float(v.std()), 1), sha = hashlib.sha256(v.tobytes()).hexdigest()[:12], same = bool((d == 0).all()), max_diff = int(d.max()), sampling = re.findall(r"sampling[^\n]*completed, taking ([\d.]+)s", log)); note(json.dumps(r))
            if turn < 2: Image.fromarray(v).save(ART / f"{r['name']}.jpg", quality = 92)
        if turn > 1: continue
        M = fetch(FILES["wan5"]); server(M); c = ask("capabilities").get("samplers", []); R["cells"].append({"name": f"samplers_{tag}", "unipc": "unipc" in c, "list": c}); note(json.dumps(R["cells"][-1]))
        for arm in (["euler", "unipc"] if "unipc" in c else ["euler"]):
            for i in g["clips"]:
                r = {"name": f"wan5_{tag}_{arm}_{i}"}; R["cells"].append(r)
                j, _, s, log = job("vid_gen", {"prompt": VP[i], "negative_prompt": "", "width": w, "height": h, "video_frames": n, "fps": 24, "seed": 42 + 7 * i, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 5.0}, "sample_steps": 20, "flow_shift": 8.0, "sample_method": arm, "scheduler": "simple"}})
                v = frames(ask(f"jobs/{j}/media", raw = True)); keep(v, r["name"]); r.update(**colour(v), s = round(s, 1), frames = len(v), sampling = re.findall(r"sampling[^\n]*completed, taking ([\d.]+)s", log), lines = re.findall(r"sampling using [^\n]*", log)[:2]); note(json.dumps(r))
try:
    T = str(W / "site"); need = ["av", "lpips"]; rc = subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--no-deps", "--target", T, *need]).returncode or 0
    if rc: subprocess.run(["uv", "pip", "install", "-q", "--no-deps", "--python", sys.executable, "--target", T, *need], check = True)
    sys.path.append(T); import av, lpips, torch, PIL  # noqa: F401
    unpack(ZIP, "engine")
    R["samplers"] = re.findall(r"--(?:sampling-method|scheduler)[^\n]*\n?[^\n]*", subprocess.run([str(W / "engine/sd-cli"), "--help"], capture_output = True, text = True, env = {**ENV, "LD_LIBRARY_PATH": str(W / "engine")}).stdout)[:4]; note(R["samplers"])
    for g in PLAN["groups"]:
        try: (pins if g.get("kind") == "pins" else tests if g.get("kind") == "tests" else dev if g.get("kind") == "dev" else nodes if g.get("kind") == "nodes" else sweep if g.get("kind") == "sweep" else ops if g.get("kind") == "ops" else switch if g.get("kind") == "switch" else names if g.get("kind") == "names" else other if g.get("kind") == "other" else forward if g.get("kind") == "forward" else wan if g["model"] in ("wan5", "wan21", "a14b", "turbo5", "fastwan5") else pictures)(g)
        except Exception: R["group_error"] = R.get("group_error", "") + traceback.format_exc()[-2500:]; note(R["group_error"])
        stop()
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3000:]; print(R["error"], flush = True)
stop(); R["min"] = round(mins(), 1); save(); shutil.rmtree(W, ignore_errors = True)
