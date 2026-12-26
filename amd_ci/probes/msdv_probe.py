#!/usr/bin/env python3
"""One sd-server with LTX-2.5: the same latent decoded whole, in frame tiles and in picture tiles. Head state only."""
import argparse, base64, io, json, os, re, shutil, socket, subprocess, sys, threading, time, traceback, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "msd"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--budget", type = float, default = 42)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "msdv"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "msdv"; ART.mkdir(exist_ok = True)
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
TAG = "master-982-0518b34-u9a9d80d"; ZIP = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"
REPO = "unsloth/LTX-2.5-GGUF"; F = {"diffusion-model": "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", "vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors", "audio-vae": "vae/ltx-2.5-audio-vae-bf16.safetensors", "llm": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", "up": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors"}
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
        cmd = [EXE, *(x for k in ("diffusion-model", "vae", "audio-vae", "llm") for x in ("--" + k, M[k])), "--listen-ip", "127.0.0.1", "--listen-port", s.port, "--lora-model-dir", e, "--embd-dir", e, "--hires-upscalers-dir", M["up"].parent, "-v", "--rng", "cpu"]
        s.q = subprocess.Popen(list(map(str, cmd)), stdout = s.f, stderr = subprocess.STDOUT, env = {**ENV, **env})
        for _ in range(600):
            if s.q.poll() is not None: raise RuntimeError("engine ended: " + s.text()[-600:])
            try: urllib.request.urlopen(f"http://127.0.0.1:{s.port}/sdcpp/v1/capabilities", timeout = 5).read(); return
            except OSError: time.sleep(0.5)
    def text(s): return s.log.read_text("utf-8", "replace")
    def ask(s, path, body = None): return json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.port}/sdcpp/v1/{path}", data = None if body is None else json.dumps(body).encode(), headers = {"Content-Type": "application/json"}), timeout = 120))
    def media(s, i): return urllib.request.urlopen(f"http://127.0.0.1:{s.port}/sdcpp/v1/jobs/{i}/media", timeout = 300).read()
    def end(s): s.q.kill(); s.q.wait(60); s.f.close()
KEPT = {}; srv = None; srv_env = None
def frames(b):
    import av, numpy as np
    with av.open(io.BytesIO(b)) as c: return np.stack([f.to_ndarray(format = "rgb24") for f in c.decode(video = 0)])
def cell(name, w, h, n, tiling = None, short = False, ref = None, keep = False, env = {}):
    global srv, srv_env
    if (time.time() - T0) / 60 > a.budget: R["cells"].append({"name": name, "size": f"{w}x{h}x{n}", "error": "no time"}); save(); return
    if srv is not None and env != srv_env: srv.end(); srv = None
    if srv is None or srv.q.poll() is not None: srv = Server(env); srv_env = env
    import numpy as np
    at = len(srv.text()); r = {"name": name, "size": f"{w}x{h}x{n}", "tiling": tiling, "env": env, "latent_cells": (w // 32) * (h // 32) * ((n - 1) // 8 + 1)}; R["cells"].append(r); peak = [0]; on = [True]
    def watch():
        while on[0]: peak[0] = max(peak[0], gtt()); time.sleep(0.1)
    th = threading.Thread(target = watch, daemon = True); th.start(); t = time.time(); s1, s2 = (Q1, Q2) if short else (S1, S2)
    b = {"prompt": "Ocean waves crash against dark rocks at sunset while seagulls fly past, slow aerial shot", "width": w // 2, "height": h // 2, "video_frames": n, "fps": 24, "seed": 42, "strength": 1.0, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 1.0}, "sample_steps": len(s1) - 1, "sample_method": "euler", "custom_sigmas": s1}, "hires": {"enabled": True, "upscaler": M["up"].stem, "custom_sigmas": s2}}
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
    on[0] = False; r["s"] = round(time.time() - t, 1); r["gtt_peak"] = peak[0]; g = srv.text()[at:]
    r["decode_s"] = [float(x) for x in re.findall(r"computing vae decode graph completed, taking ([\d.]+)s", g)] or [float(x) for x in re.findall(r"decode_first_stage completed, taking ([\d.]+)s", g)]
    r["tiles"] = len(re.findall(r"temporal tile \d+/\d+", g)) or (re.findall(r"tiles?[^\n]{0,60}", g)[:1] or None); r["log"] = [l[:260] for l in g.replace("\r", "\n").splitlines() if re.search(r"vae|decode|lost|tile|submission|conv|\[E\]|\[W\]", l, re.I)][-14:]
    if r.get("error"): srv.end(); srv = None
    say(json.dumps({k: v for k, v in r.items() if k not in ("log", "psnr_per_frame")})); save(); return r
try:
    for f in ("/sys/module/amdgpu/parameters/lockup_timeout", "/proc/version"):
        try: R[f] = Path(f).read_text().strip()[:200]
        except Exception as e: R[f] = repr(e)[:100]
    subprocess.run([sys.executable, "-m", "venv", str(W / "v")], check = True); PY = W / "v/bin/python"; subprocess.run([str(PY), "-m", "pip", "-q", "install", "numpy", "av", "pillow"], check = True); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
    subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(W / "e.zip"), ZIP], check = True); zipfile.ZipFile(W / "e.zip").extractall(W / "e"); EXE = next((W / "e").rglob("sd-server")); EXE.chmod(0o755); ENV["LD_LIBRARY_PATH"] = str(EXE.parent)
    import hubpin; base = hubpin.start(); M = {}
    for k, n in F.items(): M[k] = W / "m" / n; M[k].parent.mkdir(parents = True, exist_ok = True); subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(M[k]), f"{base}/{REPO}/resolve/main/{n}"], check = True, env = ENV); say(n, M[k].stat().st_size >> 20, "MiB")
    say("host", {k: v for k, v in R.items() if k.startswith("/")}); T = {"temporal_tiling": True}; P = {"enabled": True, "tile_size_w": 512, "tile_size_h": 512, "target_overlap": 0.25}
    ONE = {"GGML_VK_MAX_NODES_PER_SUBMIT": "1"}; SER = {"GGML_VK_SERIALIZE_SUBMISSIONS": "1"}; mid = (960, 512, 49)
    cell("mid_whole", *mid, keep = True); cell("mid_whole_again", *mid, ref = "mid_whole"); cell("mid_frames4", *mid, T, ref = "mid_whole", keep = True); cell("mid_frames4_o2", *mid, {**T, "extra_tiling_args": "temporal_tile_frames=4,temporal_tile_overlap=2"}, ref = "mid_whole", keep = True); cell("mid_both", *mid, {**T, "enabled": True}, ref = "mid_whole", keep = True)
    cell("big_whole_33", 1280, 704, 33, short = True); cell("big_whole_41", 1280, 704, 41, short = True); cell("big_whole_49", 1280, 704, 49, short = True)
    cell("big_one", 1280, 704, 121, short = True, env = ONE); cell("big_serial", 1280, 704, 57, short = True, env = SER)
    cell("wide_frames4", 1920, 1088, 25, T, short = True); cell("wide_both", 1920, 1088, 25, {**T, "enabled": True}, short = True)
    try: R["dmesg"] = subprocess.run("dmesg 2>&1 | grep -i 'amdgpu\\|timeout\\|reset' | tail -12", shell = True, capture_output = True, text = True).stdout[-1800:]
    except Exception as e: R["dmesg"] = repr(e)
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-1500:]; print(R["error"], flush = True)
if srv: srv.end()
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
