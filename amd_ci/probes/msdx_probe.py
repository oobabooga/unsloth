#!/usr/bin/env python3
"""One sd-server with Wan 2.2 5B or Wan 2.1 1.3B: frame tiles of 1 to 4, picture tiles, one piece. Head state only."""
import argparse, base64, io, json, os, re, shutil, socket, subprocess, sys, threading, time, traceback, urllib.request, zipfile
from pathlib import Path
H = Path(__file__).resolve().parent / "msd"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--budget", type = float, default = 36)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1))
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or out.parent).resolve() / "msdv"; W.mkdir(parents = True, exist_ok = True); ART = out.parent / "msdv"; ART.mkdir(exist_ok = True)
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
TAG = "master-982-0518b34-u9a9d80d"; ZIP = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"
T5 = ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q8_0.gguf"); SETS = {"5b": {"diffusion-model": ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"), "vae": ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors"), "t5xxl": T5}, "1.3b": {"diffusion-model": ("samuelchristlie/Wan2.1-T2V-1.3B-GGUF", "Wan2.1-T2V-1.3B-Q4_K_M.gguf"), "vae": ("QuantStack/Wan2.2-T2V-A14B-GGUF", "VAE/Wan2.1_VAE.safetensors"), "t5xxl": T5}}
def gtt():
    try: return sum(int(f.read_text()) >> 20 for f in Path("/sys/class/drm").glob("card*/device/mem_info_gtt_used"))
    except Exception: return 0
class Server:
    n = 0
    def __init__(s, which):
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); s.port = k.getsockname()[1]
        Server.n += 1; s.log = ART / f"engine{Server.n}.log"; s.f = open(s.log, "wb"); e = W / "empty"; e.mkdir(exist_ok = True)
        cmd = [EXE, *(x for k in SETS[which] for x in ("--" + k, M[SETS[which][k]])), "--listen-ip", "127.0.0.1", "--listen-port", s.port, "--lora-model-dir", e, "--embd-dir", e, "-v", "--rng", "cpu"]
        s.q = subprocess.Popen(list(map(str, cmd)), stdout = s.f, stderr = subprocess.STDOUT, env = ENV)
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
def cell(name, w, h, n, tiling = None, which = "5b", ref = None, keep = False, seconds = 420):
    global srv, srv_env
    if (time.time() - T0) / 60 > a.budget: R["cells"].append({"name": name, "size": f"{w}x{h}x{n}", "error": "no time"}); save(); return
    if srv is not None and which != srv_env: srv.end(); srv = None
    if srv is None or srv.q.poll() is not None: srv = Server(which); srv_env = which
    import numpy as np
    at = len(srv.text()); r = {"name": name, "size": f"{w}x{h}x{n}", "tiling": tiling, "which": which, "latent_cells": (w // 16) * (h // 16) * ((n - 1) // 4 + 1)}; R["cells"].append(r); peak = [0]; on = [True]
    def watch():
        while on[0]: peak[0] = max(peak[0], gtt()); time.sleep(0.1)
    th = threading.Thread(target = watch, daemon = True); th.start(); t = time.time()
    b = {"prompt": "Ocean waves crash against dark rocks at sunset while seagulls fly past, slow aerial shot", "width": w, "height": h, "video_frames": n, "fps": 24, "seed": 42, "strength": 1.0, "output_format": "avi_raw", "sample_params": {"guidance": {"txt_cfg": 5.0}, "sample_steps": 2, "sample_method": "euler", "flow_shift": 8.0}}
    if tiling: b["vae_tiling_params"] = tiling
    try:
        j = srv.ask("vid_gen", b)
        while True:
            time.sleep(0.4)
            if srv.q.poll() is not None: raise RuntimeError(f"engine ended {srv.q.returncode}")
            k = srv.ask(f"jobs/{j['id']}")
            if k.get("status") in ("completed", "failed", "cancelled"): break
            if time.time() - t > seconds: srv.end(); raise RuntimeError(f"slower than {seconds} s")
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
    r["tiles"] = len(re.findall(r"temporal tile \d+/\d+", g)) or (re.findall(r"tiles?[^\n]{0,60}", g)[:1] or None); r["log"] = [l[:260] for l in g.replace("\r", "\n").splitlines() if re.search(r"vae|decode|lost|tile|submission|conv|alloc|retry|memory|\[E\]|\[W\]", l, re.I)][-24:]
    if r.get("error"): srv.end(); srv = None
    say(json.dumps({k: v for k, v in r.items() if k not in ("log", "psnr_per_frame")})); save(); return r
try:
    for f in ("/sys/module/amdgpu/parameters/lockup_timeout", "/proc/version"):
        try: R[f] = Path(f).read_text().strip()[:200]
        except Exception as e: R[f] = repr(e)[:100]
    subprocess.run([sys.executable, "-m", "venv", str(W / "v")], check = True); PY = W / "v/bin/python"; subprocess.run([str(PY), "-m", "pip", "-q", "install", "numpy", "av", "pillow"], check = True); sys.path.insert(0, str(next((W / "v/lib").glob("python*/site-packages"))))
    subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(W / "e.zip"), ZIP], check = True); zipfile.ZipFile(W / "e.zip").extractall(W / "e"); EXE = next((W / "e").rglob("sd-server")); EXE.chmod(0o755); ENV["LD_LIBRARY_PATH"] = str(EXE.parent)
    import hubpin; base = hubpin.start(); M = {}
    for repo, n in {x for f in SETS.values() for x in f.values()}: q = M[(repo, n)] = W / "m" / n; q.parent.mkdir(parents = True, exist_ok = True); subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-all-errors", "-o", str(q), f"{base}/{repo}/resolve/main/{n}"], check = True, env = ENV); say(n, q.stat().st_size >> 20, "MiB")
    def T(n): return {"temporal_tiling": True, "extra_tiling_args": f"temporal_tile_frames={n}"}
    P = {"enabled": True}
    cell("big_frames1", 1280, 704, 25, T(1), keep = True)
    cell("mid_frames1", 832, 480, 25, T(1), keep = True); cell("mid_frames2", 832, 480, 25, T(2), ref = "mid_frames1"); cell("mid_picture", 832, 480, 25, P, ref = "mid_frames1", keep = True)
    cell("v21_whole_81", 832, 480, 81, which = "1.3b", keep = True); cell("v21_frames4_81", 832, 480, 81, T(4), which = "1.3b", ref = "v21_whole_81")
    cell("v21_big_whole", 1280, 720, 33, which = "1.3b"); cell("v21_big_frames4", 1280, 720, 33, T(4), which = "1.3b", ref = "v21_big_whole"); cell("v21_big_frames2", 1280, 720, 33, T(2), which = "1.3b", ref = "v21_big_whole")
    cell("big_picture", 1280, 704, 25, P, ref = "big_frames1", keep = True)
    cell("default_frames1", 1280, 704, 49, T(1), seconds = 760)
    try: R["dmesg"] = subprocess.run("dmesg 2>&1 | grep -i 'amdgpu\\|timeout\\|reset' | tail -12", shell = True, capture_output = True, text = True).stdout[-1800:]
    except Exception as e: R["dmesg"] = repr(e)
    R["done"] = True
except Exception: R["error"] = traceback.format_exc()[-1500:]; print(R["error"], flush = True)
if srv: srv.end()
R["min"] = round((time.time() - T0) / 60, 1); save(); shutil.rmtree(W, ignore_errors = True)
