#!/usr/bin/env python3
"""Video decode on Vulkan: ready engines or two builds, clips compared frame by frame, one arm per set of switches. Base state only; plan.json says which."""
import argparse, base64, hashlib, io, json, os, re, shutil, socket, subprocess, sys, threading, time, traceback, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "r32i"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--budget", type = float, default = 42)
PLAN = json.loads((H / "plan.json").read_text())
a, _ = p.parse_known_args(); a.budget = PLAN.get("budget", a.budget); out = Path(a.out).resolve(); R = {"state": a.state, "cells": [], "sum": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "base": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "r32i"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "r32i"; ART.mkdir(exist_ok = True)
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
REPO = "unsloth/LTX-2.5-GGUF"; F = {"diffusion-model": "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", "vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors", "audio-vae": "vae/ltx-2.5-audio-vae-bf16.safetensors", "llm": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", "up": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"}
WIN = os.name == "nt"; U5 = ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf")
MODELS = {"ltx": {k: (REPO, n) for k, n in F.items()},
 "ltx23": {"diffusion-model": ("unsloth/LTX-2.3-GGUF", "distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf"), "vae": ("unsloth/LTX-2.3-GGUF", "vae/ltx-2.3-22b-distilled_video_vae.safetensors"), "audio-vae": ("unsloth/LTX-2.3-GGUF", "vae/ltx-2.3-22b-distilled_audio_vae.safetensors"), "embeddings-connectors": ("unsloth/LTX-2.3-GGUF", "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors"), "llm": ("unsloth/gemma-3-12b-it-qat-GGUF", "gemma-3-12b-it-qat-UD-Q4_K_XL.gguf")},
 "wan5": {"diffusion-model": ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"), "vae": ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors"), "t5xxl": U5},
 "wan21": {"diffusion-model": ("samuelchristlie/Wan2.1-T2V-1.3B-GGUF", "Wan2.1-T2V-1.3B-Q4_K_M.gguf"), "vae": ("QuantStack/Wan2.2-T2V-A14B-GGUF", "VAE/Wan2.1_VAE.safetensors"), "t5xxl": U5},
 "klein3": {"diffusion-model": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q6_K.gguf"), "vae": ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"), "llm": ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf")},
 "zimage": {"diffusion-model": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), "vae": ("unsloth/Z-Image-Turbo", "vae/diffusion_pytorch_model.safetensors"), "llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")}}
WAN = False
S1 = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]; S2 = [0.85, 0.725, 0.421875, 0.0]; Q1, Q2 = [1.0, 0.909375, 0.0], [0.85, 0.0]
try:
    from core_sigmas import S1 as _1, S2 as _2; S1, S2 = list(_1), list(_2)
except ImportError: pass
COUNT = None
def watch_windows():
    """One PowerShell that writes the graphics memory in use (all processes, MiB) twice a second."""
    global COUNT; COUNT = W / "mem.txt"; ps = "while($true){ $s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage','\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | Measure-Object CookedValue -Sum; [math]::Round($s.Sum/1MB) | Out-File -Append -Encoding ascii '" + str(COUNT) + "' }"
    return subprocess.Popen(["powershell", "-NoProfile", "-Command", ps], stdout = subprocess.DEVNULL, stderr = subprocess.DEVNULL)
def gtt():
    if WIN:
        try: return int(COUNT.read_text().split()[-1])
        except Exception: return 0
    try: return max(v - CARDS.get(k, 0) for k, v in cards().items())
    except Exception: return 0
def cards():
    """Graphics memory in use per card (its own + shared), MiB. /sys shows every card of the host, so the peak is the card that grew most."""
    o = {}
    for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"):
        try: o[f.parts[-3]] = (int(f.read_text()) + int((f.parent / "mem_info_vram_used").read_text())) >> 20
        except Exception: pass
    return o
CARDS = cards()
class Server:
    n = 0
    def __init__(s, env, exe, args = ()):
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); s.port = k.getsockname()[1]
        Server.n += 1; s.log = ART / f"engine{Server.n}.log"; s.f = open(s.log, "wb"); e = W / "empty"; e.mkdir(exist_ok = True)
        cmd = [exe, *(x for k in M if k != "up" for x in ("--" + k, M[k])), "--listen-ip", "127.0.0.1", "--listen-port", s.port, "--lora-model-dir", e, "--embd-dir", e, *([] if WAN or "up" not in M else ["--hires-upscalers-dir", M["up"].parent]), "-v", "--rng", "cpu", *args]
        s.q = subprocess.Popen(list(map(str, cmd)), stdout = s.f, stderr = subprocess.STDOUT, env = {**ENV, **env, **({} if WIN else {"LD_LIBRARY_PATH": str(exe.parent)})})
        for _ in range(600):
            if s.q.poll() is not None: raise RuntimeError("engine ended: " + s.text()[-600:])
            try: urllib.request.urlopen(f"http://127.0.0.1:{s.port}/sdcpp/v1/capabilities", timeout = 5).read(); return
            except OSError: time.sleep(0.5)
    def text(s): return s.log.read_text("utf-8", "replace")
    def ask(s, path, body = None): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.port}/sdcpp/v1/{path}", data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json"}), timeout = 120))
    def media(s, i): return urllib.request.urlopen(f"http://127.0.0.1:{s.port}/sdcpp/v1/jobs/{i}/media", timeout = 300).read()
    def anon(s):
        try: return int(re.search(r"RssAnon:\s+(\d+)", Path(f"/proc/{s.q.pid}/status").read_text())[1]) >> 10
        except Exception: return None
    def end(s): s.q.kill(); s.q.wait(60); s.f.close()
def note(x): R["sum"].append(x); print(x, flush = True); save()
SDK = "1.4.328.1"; SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"
def run(c, limit = 1500, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = W, env = {**ENV, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = limit)
    if q.returncode: (ART / "failed.log").write_text(q.stdout[-400000:]); print("\n".join(l for l in q.stdout.splitlines() if "error" in l.lower() or "FAILED" in l)[:4000], flush = True); raise RuntimeError(f"rc {q.returncode}: {c[:200]}\n{q.stdout[-3000:]}")
    return q.stdout
def build():
    t = time.time(); S = W / "sdk/x86_64"
    run(f"curl -fsSL --retry 5 --retry-all-errors -o s.tar.xz https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz & git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q {PLAN['rev']}; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; git apply {H}/engine.patch; cd ..; wait; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; python3 -m venv b; b/bin/pip install -q ninja cmake"); note(f"setup {time.time() - t:.0f} s")
    e = dict(PATH = f"{W}/b/bin:{S}/bin:" + ENV["PATH"], VULKAN_SDK = str(S)); g = "-DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON"
    o = run(f"cd f; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF {g} -DSD_VULKAN=ON; cmake --build build --target sd-server sd-cli", **e); (ART / "build.log").write_text(o[-200000:])
    I = "-std=c++17 -O2 -mavx2 -mf16c -DGGML_MAX_NAME=160 -Isrc -Iinclude -Iggml/include -Iggml/src -Ithirdparty"; L = f"-Wl,--start-group $(find build -name '*.a') -Wl,--end-group -L{S}/lib -lvulkan -lgomp -lpthread -ldl"
    def keep(arm): run(f"mkdir -p {arm}; cp f/build/bin/sd-server f/build/bin/sd-cli {arm}/"); note(f"{arm} built {time.time() - t:.0f} s sd-server " + hashlib.sha256((W / arm / "sd-server").read_bytes()).hexdigest()[:12])
    keep("head")
    if PLAN.get("test"):
        try: run(f"cd f; g++ {I} scripts/unsloth/{PLAN.get('test_file', 'test-vulkan-winograd.cpp')} -o {W}/convtest {L}", **e)
        except Exception as x: R["kit_error"] = f"convtest: {str(x)[-1500:]}"; note(f"NOT BUILT convtest: {str(x)[-900:]}")
    if PLAN.get("sweep"):
        try: run(f"cd f; g++ {I} -Iscripts/unsloth {H}/{PLAN['sweep']} -o {W}/sweep {L}", **e)
        except Exception as x: R["kit_error"] = f"sweep: {str(x)[-1500:]}"; note(f"NOT BUILT sweep: {str(x)[-900:]}")
    if PLAN.get("limit"):
        try: run(f"cd f; g++ {I} {H}/bench-limit.cpp -o {W}/limit {L}", **e)
        except Exception as x: R["kit_error"] = f"limit: {str(x)[-1500:]}"; note(f"NOT BUILT limit: {str(x)[-900:]}")
    if PLAN.get("head_only"): return
    o = run(f"cd f; git apply -R {H}/engine.patch; git diff --stat -- src; cmake --build build --target sd-server sd-cli", **e); keep("base"); run(f"tar -czf {ART}/engines.tgz head base")
PROMPTS = ["a red fox in the snow, morning light", "a glass of orange juice on a wooden table by a window, soft shadows", "an old lighthouse on a cliff in a storm, waves, dramatic sky", "a small bakery at night with a neon sign that says OPEN, rain on the street"]
def pictures(c):
    """One loaded engine, one picture to warm up and three that count, each with its own prompt."""
    import numpy as np
    from PIL import Image
    r = {"name": c["name"], "arm": c["arm"], "model": MODEL, "args": c["args"], "size": "1024x1024", "pic_s": [], "sha": [], "psnr": []}; R["cells"].append(r); peak = [0]; on = [True]; s = None
    def watch():
        while on[0]: peak[0] = max(peak[0], gtt()); time.sleep(0.1)
    threading.Thread(target = watch, daemon = True).start(); t0 = time.time()
    try:
        s = Server(c.get("env", {}), ENG[c["arm"]], tuple(c["args"])); r["load_s"] = round(time.time() - t0, 1)
        for i, p in enumerate(PROMPTS):
            b = {"prompt": p, "width": 1024, "height": 1024, "seed": 42 + i, "batch_count": 1, "output_format": "png", "sample_params": {"guidance": {"txt_cfg": 1.0}, "sample_steps": c["steps"], "sample_method": "euler", **({"flow_shift": c["flow"]} if c.get("flow") else {})}}
            t = time.time(); j = s.ask("img_gen", b)
            while True:
                time.sleep(0.05)
                if s.q.poll() is not None: raise RuntimeError(f"engine ended {s.q.returncode}")
                k = s.ask(f"jobs/{j['id']}")
                if k.get("status") in ("completed", "failed", "cancelled"): break
                if time.time() - t > 600: raise RuntimeError("slower than 600 s")
            dt = round(time.time() - t, 2)
            if k["status"] != "completed": raise RuntimeError(str(k.get("error"))[:300])
            x = np.asarray(Image.open(io.BytesIO(base64.b64decode(k["result"]["images"][0]["b64_json"]))).convert("RGB")); r["sha"].append(hashlib.sha256(x.tobytes()).hexdigest()[:12]); r["pic_s"].append(dt); Image.fromarray(x).save(ART / f"{c['name']}_{i}.png")
            first = KEPT.setdefault(("pic", i), x); m = float(((x.astype(np.float32) - first.astype(np.float32)) ** 2).mean()); r["psnr"].append(round(float(10 * np.log10(65025 / max(1e-9, m))), 1))
        r["median_s"] = sorted(r["pic_s"][1:])[1]
    except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:400]}"
    on[0] = False; r["card_mib"] = peak[0]
    if s:
        r["anon_mib"] = s.anon(); g = s.text(); r["fit"] = [l.strip()[:200] for l in g.splitlines() if "auto-fit" in l][:2]; r["lost"] = [l[:200] for l in g.splitlines() if "lost" in l.lower()][:2]
        r["encoder_s"] = [float(v) for v in re.findall(r"get_learned_condition completed, taking ([\d.]+)s", g)]; r["decode_s"] = [float(v) for v in re.findall(r"decode_first_stage completed, taking ([\d.]+)s", g)]; r["sampling_s"] = [float(v) for v in re.findall(r"sampling completed, taking ([\d.]+)s", g)]; s.end()
    say(json.dumps(r)); save()
KEPT = {}; srv = None; srv_env = None
def frames(b):
    import av, numpy as np
    with av.open(io.BytesIO(b)) as c: return np.stack([f.to_ndarray(format = "rgb24") for f in c.decode(video = 0)])
def cell(name, w, h, n, tiling = None, short = False, ref = None, keep = False, env = {}, arm = "head", seed = 42, args = (), prompt = None):
    global srv, srv_env
    if (time.time() - T0) / 60 > a.budget: R["cells"].append({"name": name, "size": f"{w}x{h}x{n}", "error": "no time"}); save(); return
    if srv is not None and (arm, env, args) != srv_env: srv.end(); srv = None
    if srv is None or srv.q.poll() is not None: srv = Server(env, ENG[arm], args); srv_env = (arm, env, args)
    import numpy as np
    at = len(srv.text()); r = {"name": name, "size": f"{w}x{h}x{n}", "tiling": tiling, "seed": seed, "arm": arm, "model": MODEL, "env": env, "args": list(args), "latent_cells": (w // 16) * (h // 16) * ((n - 1) // 4 + 1) if WAN else (w // 32) * (h // 32) * ((n - 1) // 8 + 1)}; R["cells"].append(r); peak = [0]; on = [True]
    def watch():
        while on[0]: peak[0] = max(peak[0], gtt()); time.sleep(0.1)
    th = threading.Thread(target = watch, daemon = True); th.start(); t = time.time(); s1, s2 = (Q1, Q2) if short else (S1, S2)
    b = {"prompt": prompt or "Ocean waves crash against dark rocks at sunset while seagulls fly past, slow aerial shot", "width": w // 2, "height": h // 2, "video_frames": n, "fps": 24, "seed": seed, "strength": 1.0, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 1.0}, "sample_steps": len(s1) - 1, "sample_method": "euler", "custom_sigmas": s1}, "hires": {"enabled": True, "upscaler": "" if WAN or "up" not in M else M["up"].stem, "custom_sigmas": s2}}
    if "up" not in M and not WAN: b.pop("hires"); b.update(width = w, height = h)
    if WAN: b.pop("hires"); b.update(width = w, height = h, sample_params = {"guidance": {"txt_cfg": 5.0}, "sample_steps": (2 if short else 6), "sample_method": "euler", "flow_shift": 8.0})
    if tiling: b["vae_tiling_params"] = tiling
    try:
        j = srv.ask("vid_gen", b)
        while True:
            time.sleep(0.4)
            if srv.q.poll() is not None: raise RuntimeError(f"engine ended {srv.q.returncode}")
            k = srv.ask(f"jobs/{j['id']}")
            if k.get("status") in ("completed", "failed", "cancelled"): break
            if time.time() - t > 900: raise RuntimeError("slower than 900 s")
        if k["status"] != "completed": raise RuntimeError(str(k.get("error"))[:300])
        v = frames(srv.media(j["id"])); r["frames"] = len(v); r["std"] = round(float(v.std()), 1); r["sha"] = hashlib.sha256(v.tobytes()).hexdigest()[:16]
        from PIL import Image
        if keep:
            for i in np.linspace(0, len(v) - 1, 13).round().astype(int): Image.fromarray(v[i]).save(ART / f"{name}_{i:03d}.png")
        else: Image.fromarray(v[len(v) // 2]).save(ART / f"{name}_mid.png")
        for one in [ref] if isinstance(ref, str) else ref or []:
            if one not in KEPT or KEPT[one].shape != v.shape: continue
            d = (v.astype(np.int16) - KEPT[one]); e = [float((x.astype(np.float32) ** 2).mean()) for x in d]; db = lambda m: round(float(10 * np.log10(255 ** 2 / max(1e-9, m))), 2)
            r.setdefault("against", {})[one] = dict(same = bool((d == 0).all()), mad = round(float(np.abs(d).mean()), 3), psnr = db(np.mean(e)), worst_frame_psnr = db(max(e)))
            if len(r["against"]) == 1: r.update(r["against"][one])
        if keep: KEPT[name] = v
    except Exception as x: r["error"] = f"{type(x).__name__}: {str(x)[:400]}"
    on[0] = False; r["s"] = round(time.time() - t, 1); r["gtt_peak"] = peak[0]; g = srv.text()[at:]; r["compute_mb"] = sorted({l.strip()[-160:] for l in g.replace("\r", "\n").splitlines() if "compute buffer size" in l})
    r["prompt_s"] = [float(x) for x in re.findall(r"get_learned_condition completed, taking ([\d.]+)s", g)]; r["encoder_ms"] = [int(x) for x in re.findall(r"computing (?:LTXAV )?condition graph completed, taking (\d+) ms", g)]; r["prompt_cache"] = re.findall(r"conditioning cache (hit|stored)", g)
    r["decode_s"] = [float(x) for x in re.findall(r"computing vae decode graph completed, taking ([\d.]+)s", g)] or [float(x) for x in re.findall(r"decode_first_stage completed, taking ([\d.]+)s", g)]
    r["peak"] = re.findall(r"PEAK [^\n]*", g)[-1:]; r["fallback"] = [l[:200] for l in g.splitlines() if "retrying" in l or "does not fit" in l][:3]
    r["tiles"] = len(re.findall(r"temporal tile \d+/\d+", g)) or (re.findall(r"tiles?[^\n]{0,60}", g)[:1] or None); r["log"] = [l[:260] for l in g.replace("\r", "\n").splitlines() if re.search(r"vae|decode|lost|tile|submission|conv|\[E\]|\[W\]", l, re.I)][-14:]
    r["kernels_on"] = "kernels for video decoders" in srv.text(); r["lost"] = [l[:200] for l in g.splitlines() if "lost" in l.lower()][:2]
    if r.get("error"): srv.end(); srv = None
    say(json.dumps({k: v for k, v in r.items() if k not in ("log", "psnr_per_frame")})); save(); return r
try:
    for f in () if WIN else ("/sys/module/amdgpu/parameters/lockup_timeout", "/proc/version"):
        try: R[f] = Path(f).read_text().strip()[:200]
        except Exception as e: R[f] = repr(e)[:100]
    if WIN: subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--target", str(W / "site"), "numpy", "av", "pillow"], check = True); sys.path.insert(0, str(W / "site"))
    else: subprocess.run([sys.executable, "-m", "venv", str(W / "v")], check = True); subprocess.run([str(W / "v/bin/python"), "-m", "pip", "-q", "install", "numpy", "av", "pillow"], check = True); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
    try: import vklimits; R["limits"] = vklimits.limits(); note("LIMITS " + json.dumps(R["limits"]))
    except Exception as e: note(f"LIMITS not read: {e!r}")
    if WIN: PS = watch_windows()
    if PLAN.get("engines"):
        for k, (url, sha) in PLAN["engines"]["win" if WIN else "linux"].items():
            z = W / f"{k}.zip"; subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(z), url], check = True)
            if hashlib.sha256(z.read_bytes()).hexdigest() != sha.lower(): raise RuntimeError("engine zip: wrong sha256")
            zipfile.ZipFile(z).extractall(W / k)
            if not WIN: subprocess.run(["chmod", "-R", "u+x", str(W / k)])
    elif (H / "engine/sd-server").exists(): shutil.copytree(H / "engine", W / "head"); (W / "head/sd-server").chmod(0o755)
    elif PLAN.get("engine"):
        z = W / "e.zip"; subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(z), PLAN["engine"]], check = True)
        if hashlib.sha256(z.read_bytes()).hexdigest() != PLAN["engine_sha"].lower(): raise RuntimeError("engine zip: wrong sha256")
        zipfile.ZipFile(z).extractall(W)
    else: build()
    x = ".exe" if WIN else ""; ENG = {k: next(iter(sorted((W / k).rglob(f"sd-server{x}"))), None) for k in ("base", "head")}; ENG = {k: v for k, v in ENG.items() if v}; note(f"engines {ENG}"); R["differ"] = [] if len(ENG) < 2 else [f.name for f in sorted((W / "head").iterdir()) if hashlib.sha256(f.read_bytes()).digest() != hashlib.sha256((W / "base" / f.name).read_bytes()).digest()]; note(f"files that differ between base and head: {R['differ']}")
    if (W / "convtest").exists():
        q = subprocess.run([str(W / "convtest"), "--time"], cwd = W, env = ENV, capture_output = True, text = True, errors = "replace", timeout = 1200); (ART / "test.log").write_text(q.stdout + q.stderr); [note(l) for l in q.stdout.splitlines() if l.startswith(("RESULT", "device"))]; note(f"test rc {q.returncode}"); R["test_rc"] = q.returncode
        if PLAN.get("test_off"):
            q = subprocess.run([str(W / "convtest"), "--time"], cwd = W, env = {**ENV, **PLAN["test_off"]}, capture_output = True, text = True, errors = "replace", timeout = 600); (ART / "test_off.log").write_text(q.stdout + q.stderr); [note(f"OLD WAY {PLAN['test_off']}: {l}") for l in q.stdout.splitlines() if l.startswith("RESULT")]; note(f"test the old way rc {q.returncode}"); R["test_off_rc"] = q.returncode
    if (W / "sweep").exists():
        q = subprocess.run([str(W / "sweep")], cwd = W, env = ENV, capture_output = True, text = True, errors = "replace", timeout = 900); (ART / "sweep.log").write_text(q.stdout + q.stderr); [note(l) for l in q.stdout.splitlines() if l.startswith("SWEEP")]; note(f"sweep rc {q.returncode}")
    if (W / "limit").exists():
        for c in PLAN["limit"]:
            t = time.time(); q = subprocess.run([str(W / "limit"), *map(str, c)], cwd = W, env = ENV, capture_output = True, text = True, errors = "replace", timeout = 120)
            for l in [l for l in q.stdout.splitlines() if l.startswith("LIMIT")] or ["LIMIT no line"]: note(f"{l} rc={q.returncode}")
            if q.returncode: note("  " + " | ".join(l for l in q.stderr.splitlines() if "lost" in l.lower())[:300])
    base = "https://huggingface.co"
    if not PLAN.get("direct"): import hubpin; base = hubpin.start()
    T = {"temporal_tiling": True}; WHERE = {}
    def fetch(model):
        out = {}; t = time.time()
        for k, (repo, n) in MODELS[model].items():
            p = W / "m" / repo.replace("/", "--") / n
            if not p.exists(): p.parent.mkdir(parents = True, exist_ok = True); subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(p), f"{base}/{repo}/resolve/main/{n}"], check = True, env = ENV)
            out[k] = p
        note(f"files of {model}: {sum(p.stat().st_size for p in out.values()) >> 20} MiB in {time.time() - t:.0f} s"); return out
    def picture(c):
        r = {"name": c["name"], "size": "1024x1024", "arm": c["arm"], "model": MODEL}; R["cells"].append(r); p = ART / f"{c['name']}.png"; t = time.time(); exe = W / c["arm"] / f"sd-cli{x}"
        try:
            q = subprocess.run([str(v) for v in [exe, *(y for k in M for y in ("--" + k, M[k])), "-p", "a red fox in the snow, morning light", "-W", 1024, "-H", 1024, "--steps", 4, "--cfg-scale", "1.0", "--seed", 42, "--rng", "cpu", "-v", "-o", p]], env = {**ENV, **({} if WIN else {"LD_LIBRARY_PATH": str(exe.parent)})}, capture_output = True, text = True, errors = "replace", timeout = 400); (ART / f"{c['name']}.log").write_text(q.stdout + q.stderr)
            from PIL import Image
            r["sha"] = hashlib.sha256(Image.open(p).convert("RGB").tobytes()).hexdigest()[:16]; r["vulkan"] = "Vulkan0" in q.stdout + q.stderr
        except Exception as e: r["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        r["s"] = round(time.time() - t, 1); say(json.dumps(r)); save()
    for g in PLAN["groups"]:
        if (time.time() - T0) / 60 > a.budget: note(f"NOT RUN, no time: {g['model']}"); continue
        if srv: srv.end(); srv = None
        MODEL = g["model"]; WAN = MODEL.startswith("wan"); KEPT.clear()
        try: M = fetch(MODEL)
        except Exception as e: note(f"NOT RUN {MODEL}: {e}"); R["kit_error"] = R.get("kit_error", "") + f"{MODEL}: {e}"; continue
        for c in g["cells"]:
            if "args" in c and "steps" in c: pictures(c)
            elif MODEL == "zimage": picture(c)
            else: cell(c["name"], *c["size"], T if c.get("tiled") else None, short = c.get("short", False), ref = c.get("ref"), keep = c.get("keep", False), env = c.get("env", {}), arm = c["arm"], seed = c.get("seed", 42), args = tuple(c.get("args", ())), prompt = c.get("prompt"))
    try: R["dmesg"] = subprocess.run("dmesg 2>&1 | grep -i 'amdgpu\\|timeout\\|reset' | tail -12", shell = True, capture_output = True, text = True).stdout[-1800:]
    except Exception as e: R["dmesg"] = repr(e)
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3500:]; print(R["error"], flush = True)
if srv: srv.end()
if WIN and COUNT: PS.kill()
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
