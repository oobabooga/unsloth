#!/usr/bin/env python3
"""Builds the engine with a patch, times designs of its 3D convolution, then decodes real clips in one piece with the patch off and on. Base state only; plan.json says which parts."""
import argparse, base64, io, json, os, re, shutil, socket, subprocess, sys, threading, time, traceback, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "r29y"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--budget", type = float, default = 42)
PLAN = json.loads((H / "plan.json").read_text())
a, _ = p.parse_known_args(); a.budget = PLAN.get("budget", a.budget); out = Path(a.out).resolve(); R = {"state": a.state, "cells": [], "sum": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "base": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "r29y"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "r29y"; ART.mkdir(exist_ok = True)
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
REPO = "unsloth/LTX-2.5-GGUF"; F = {"diffusion-model": "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", "vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors", "audio-vae": "vae/ltx-2.5-audio-vae-bf16.safetensors", "llm": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", "up": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"}
F = {k: (REPO, n) for k, n in F.items()}; WAN = PLAN.get("model") == "wan5"
if WAN: F = {"diffusion-model": ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"), "vae": ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors"), "t5xxl": ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf")}
S1 = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]; S2 = [0.85, 0.725, 0.421875, 0.0]; Q1, Q2 = [1.0, 0.909375, 0.0], [0.85, 0.0]
try:
    from core_sigmas import S1 as _1, S2 as _2; S1, S2 = list(_1), list(_2)
except ImportError: pass
def gtt():
    try: return sum(int(f.read_text()) >> 20 for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"))
    except Exception: return 0
class Server:
    n = 0
    def __init__(s, env):
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); s.port = k.getsockname()[1]
        Server.n += 1; s.log = ART / f"engine{Server.n}.log"; s.f = open(s.log, "wb"); e = W / "empty"; e.mkdir(exist_ok = True)
        cmd = [EXE, *(x for k in F if k != "up" for x in ("--" + k, M[k])), "--listen-ip", "127.0.0.1", "--listen-port", s.port, "--lora-model-dir", e, "--embd-dir", e, *([] if WAN else ["--hires-upscalers-dir", M["up"].parent]), "-v", "--rng", "cpu"]
        s.q = subprocess.Popen(list(map(str, cmd)), stdout = s.f, stderr = subprocess.STDOUT, env = {**ENV, **env})
        for _ in range(600):
            if s.q.poll() is not None: raise RuntimeError("engine ended: " + s.text()[-600:])
            try: urllib.request.urlopen(f"http://127.0.0.1:{s.port}/sdcpp/v1/capabilities", timeout = 5).read(); return
            except OSError: time.sleep(0.5)
    def text(s): return s.log.read_text("utf-8", "replace")
    def ask(s, path, body = None): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.port}/sdcpp/v1/{path}", data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json"}), timeout = 120))
    def media(s, i): return urllib.request.urlopen(f"http://127.0.0.1:{s.port}/sdcpp/v1/jobs/{i}/media", timeout = 300).read()
    def end(s): s.q.kill(); s.q.wait(60); s.f.close()
def note(x): R["sum"].append(x); print(x, flush = True); save()
SDK = "1.4.328.1"; SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"
def run(c, limit = 1500, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = W, env = {**ENV, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = limit)
    if q.returncode: raise RuntimeError(f"rc {q.returncode}: {c[:200]}\n{q.stdout[-3000:]}")
    return q.stdout
def build():
    t = time.time(); S = W / "sdk/x86_64"
    run(f"curl -fsSL --retry 5 --retry-all-errors -o s.tar.xz https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz & git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q {PLAN['rev']}; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; git apply {H}/engine.patch; cd ..; wait; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; python3 -m venv b; b/bin/pip install -q ninja cmake"); note(f"setup {time.time() - t:.0f} s")
    e = dict(PATH = f"{W}/b/bin:{S}/bin:" + ENV["PATH"], VULKAN_SDK = str(S)); g = "-DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON"
    o = run(f"cd f; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF {g} -DSD_VULKAN=ON; cmake --build build --target sd-server sd-cli", **e); (ART / "build.log").write_text(o[-200000:])
    I = "-std=c++17 -O2 -mavx2 -mf16c -DGGML_MAX_NAME=160 -Isrc -Iinclude -Iggml/include -Iggml/src -Ithirdparty"; L = f"-Wl,--start-group $(find build -name '*.a') -Wl,--end-group -L{S}/lib -lvulkan -lgomp -lpthread -ldl"
    run(f"cp f/build/bin/sd-server f/build/bin/sd-cli {W}/; tar -C {W} -czf {ART}/engine.tgz sd-server sd-cli"); note(f"built {time.time() - t:.0f} s")
    for on, src, exe in ((PLAN.get("rounds"), H / "bench-conv3d.cpp", "bench"), (PLAN.get("norm"), H / "bench-norm.cpp", "bench_norm"), (PLAN.get("test"), "scripts/unsloth/test-channels-last.cpp", "convtest")):
        if not on: continue
        try: run(f"cd f; g++ {I} {src} -o {W}/{exe} {L}; cp {W}/{exe} {ART}/", **e)
        except Exception as x: R["kit_error"] = R.get("kit_error", "") + f"{exe}: {str(x)[-1500:]}\n"; note(f"NOT BUILT {exe}: {str(x)[-900:]}")
KEPT = {}; srv = None; srv_env = None
def frames(b):
    import av, numpy as np
    with av.open(io.BytesIO(b)) as c: return np.stack([f.to_ndarray(format = "rgb24") for f in c.decode(video = 0)])
def c_steps(short): return 2 if short else 8
def cell(name, w, h, n, tiling = None, short = False, ref = None, keep = False, env = {}):
    global srv, srv_env
    if (time.time() - T0) / 60 > a.budget: R["cells"].append({"name": name, "size": f"{w}x{h}x{n}", "error": "no time"}); save(); return
    if srv is not None and env != srv_env: srv.end(); srv = None
    if srv is None or srv.q.poll() is not None: srv = Server(env); srv_env = env
    import numpy as np
    at = len(srv.text()); r = {"name": name, "size": f"{w}x{h}x{n}", "tiling": tiling, "env": env, "latent_cells": (w // 16) * (h // 16) * ((n - 1) // 4 + 1) if WAN else (w // 32) * (h // 32) * ((n - 1) // 8 + 1)}; R["cells"].append(r); peak = [0]; on = [True]
    def watch():
        while on[0]: peak[0] = max(peak[0], gtt()); time.sleep(0.1)
    th = threading.Thread(target = watch, daemon = True); th.start(); t = time.time(); s1, s2 = (Q1, Q2) if short else (S1, S2)
    b = {"prompt": "Ocean waves crash against dark rocks at sunset while seagulls fly past, slow aerial shot", "width": w // 2, "height": h // 2, "video_frames": n, "fps": 24, "seed": 42, "strength": 1.0, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 1.0}, "sample_steps": len(s1) - 1, "sample_method": "euler", "custom_sigmas": s1}, "hires": {"enabled": True, "upscaler": "" if WAN else M["up"].stem, "custom_sigmas": s2}}
    if WAN: b.pop("hires"); b.update(width = w, height = h, sample_params = {"guidance": {"txt_cfg": 5.0}, "sample_steps": c_steps(short), "sample_method": "euler", "flow_shift": 8.0})
    if tiling: b["vae_tiling_params"] = tiling
    try:
        j = srv.ask("vid_gen", b)
        while True:
            time.sleep(0.4)
            if srv.q.poll() is not None: raise RuntimeError(f"engine ended {srv.q.returncode}")
            k = srv.ask(f"jobs/{j['id']}")
            if k.get("status") in ("completed", "failed", "cancelled"): break
            if time.time() - t > 700: raise RuntimeError("slower than 700 s")
        if k["status"] != "completed": raise RuntimeError(str(k.get("error"))[:300])
        v = frames(srv.media(j["id"])); r["frames"] = len(v); r["std"] = round(float(v.std()), 1)
        from PIL import Image
        if keep:
            for i in np.linspace(0, len(v) - 1, 13).round().astype(int): Image.fromarray(v[i]).save(ART / f"{name}_{i:03d}.png")
        else: Image.fromarray(v[len(v) // 2]).save(ART / f"{name}_mid.png")
        if ref and ref in KEPT and KEPT[ref].shape == v.shape:
            d = (v.astype(np.int16) - KEPT[ref]); e = [float((x.astype(np.float32) ** 2).mean()) for x in d]; r.update(same = bool((d == 0).all()), mad = round(float(np.abs(d).mean()), 3), psnr = round(float(10 * np.log10(255 ** 2 / max(1e-9, np.mean(e)))), 2), worst_frame_psnr = round(float(10 * np.log10(255 ** 2 / max(1e-9, max(e)))), 2), psnr_per_frame = [round(float(10 * np.log10(255 ** 2 / max(1e-9, x))), 1) for x in e])
        if not ref: KEPT[name] = v
    except Exception as x: r["error"] = f"{type(x).__name__}: {str(x)[:400]}"
    on[0] = False; r["s"] = round(time.time() - t, 1); r["gtt_peak"] = peak[0]; g = srv.text()[at:]; r["compute_mb"] = sorted({l.strip()[-160:] for l in g.replace("\r", "\n").splitlines() if "compute buffer size" in l})
    r["decode_s"] = [float(x) for x in re.findall(r"computing vae decode graph completed, taking ([\d.]+)s", g)] or [float(x) for x in re.findall(r"decode_first_stage completed, taking ([\d.]+)s", g)]
    r["tiles"] = len(re.findall(r"temporal tile \d+/\d+", g)) or (re.findall(r"tiles?[^\n]{0,60}", g)[:1] or None); r["log"] = [l[:260] for l in g.replace("\r", "\n").splitlines() if re.search(r"vae|decode|lost|tile|submission|conv|\[E\]|\[W\]", l, re.I)][-14:]
    if r.get("error"): srv.end(); srv = None
    say(json.dumps({k: v for k, v in r.items() if k not in ("log", "psnr_per_frame")})); save(); return r
try:
    for f in ("/sys/module/amdgpu/parameters/lockup_timeout", "/proc/version"):
        try: R[f] = Path(f).read_text().strip()[:200]
        except Exception as e: R[f] = repr(e)[:100]
    subprocess.run([sys.executable, "-m", "venv", str(W / "v")], check = True); PY = W / "v/bin/python"; subprocess.run([str(PY), "-m", "pip", "-q", "install", "numpy", "av", "pillow"], check = True); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
    if PLAN.get("engine"): run(f"curl -fsSL --retry 8 --retry-all-errors -o e.tgz {PLAN['engine']}; echo '{PLAN['engine_sha']}  e.tgz' | sha256sum --check --strict; tar -xzf e.tgz")
    else: build()
    EXE = W / "sd-server"
    if (W / "convtest").exists():
        for tag, env in (("with the fix", {}), ("without the fix", {"R29Y_OLD": "1"})):
            q = subprocess.run([str(W / "convtest"), "--time"], cwd = W, env = {**ENV, **env}, capture_output = True, text = True, errors = "replace", timeout = 600); (ART / f"test_{tag.split()[0]}.log").write_text(q.stdout + q.stderr); [note(f"[{tag}] {l}") for l in q.stdout.splitlines() if l.startswith(("RESULT", "device"))]; note(f"[{tag}] test rc {q.returncode}")
    if (W / "bench").exists():
        t = time.time(); shutil.copy(H / "run_bench.sh", W); run(f"bash run_bench.sh ./bench {ART}/bench.log {PLAN['rounds']}", 2400); [note(l) for l in (ART / "bench.log").read_text().splitlines() if l.startswith("CELL")]; [note(l) for l in sorted({x for x in (ART / "bench.log").read_text().splitlines() if x.startswith("device")})]; note(f"bench {time.time() - t:.0f} s")
    if (W / "bench_norm").exists():
        t = time.time(); shutil.copy(H / "run_norm.sh", W); run(f"bash run_norm.sh ./bench_norm {ART}/norm.log", 2400); o = (ART / "norm.log").read_text().splitlines(); [note(l) for l in o if l.startswith("CELL")]; [note(l) for l in sorted({x for x in o if x.startswith("device")})]; note(f"norm {time.time() - t:.0f} s")
    if not PLAN.get("cells"): R["done"] = True; save(); shutil.rmtree(W, ignore_errors = True); sys.exit(0)
    import hubpin; base = hubpin.start(); M = {}
    for k, (repo, n) in F.items(): M[k] = W / "m" / n; M[k].parent.mkdir(parents = True, exist_ok = True); subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(M[k]), f"{base}/{repo}/resolve/main/{n}"], check = True, env = ENV); say(n, M[k].stat().st_size >> 20, "MiB")
    say("host", {k: v for k, v in R.items() if k.startswith("/")}); T = {"temporal_tiling": True}; P = {"enabled": True, "tile_size_w": 512, "tile_size_h": 512, "target_overlap": 0.25}
    ARM = {"off": {"SD_VULKAN_CONV3D_STRIPS": "0", "SD_CONV3D_AS_2D": "0"}, "strips": {"SD_CONV3D_AS_2D": "0"}, "as2d": {"SD_CONV3D_AS_2D": "1"}, "old": {"R29Y_OLD": "1"}, "new": {}, "old_perf": {"R29Y_OLD": "1", "GGML_VK_PERF_LOGGER": "1"}, "new_perf": {"GGML_VK_PERF_LOGGER": "1"}}
    for c in PLAN["cells"]: cell(c["name"], *c["size"], T if c.get("tiled") else None, short = c.get("short", False), ref = c.get("ref"), keep = c.get("keep", False), env = {**ARM[c["arm"]], **c.get("env", {})})
    try: R["dmesg"] = subprocess.run("dmesg 2>&1 | grep -i 'amdgpu\\|timeout\\|reset' | tail -12", shell = True, capture_output = True, text = True).stdout[-1800:]
    except Exception as e: R["dmesg"] = repr(e)
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-3500:]; print(R["error"], flush = True)
if srv: srv.end()
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
