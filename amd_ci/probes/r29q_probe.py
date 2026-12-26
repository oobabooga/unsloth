#!/usr/bin/env python3
"""Seconds per 1024 px picture on an integrated Radeon under Windows: upstream's ROCm build against our Vulkan build, order R V V R per model, one warm-up picture per process left out. Head state only."""
import argparse, base64, hashlib, json, os, re, shutil, socket, struct, subprocess, sys, threading, time, urllib.request, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "r29q"))
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out")
p.add_argument("--cells", default = "rocm-klein,vulkan-klein,vulkan-klein,rocm-klein,rocm-z,vulkan-z,vulkan-z,rocm-z"); p.add_argument("--sizes", default = "1024,1024,1024,1024"); p.add_argument("--rounds", type = int, default = 1); p.add_argument("--budget", type = float, default = 50)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "args": vars(a), "cells": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); GIB = 2**30
W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "r29q_work"; W.mkdir(parents = True, exist_ok = True); LOGS = out.parent / "r29q_logs"; LOGS.mkdir(parents = True, exist_ok = True)
ZIPS = {"rocm": "https://github.com/leejet/stable-diffusion.cpp/releases/download/master-982-0518b34/sd-master-0518b34-bin-win-rocm-10.1.0-x64.zip",
        "vulkan": "https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-u9a9d80d/sd-master-982-0518b34-u9a9d80d-bin-win-vulkan-x64.zip"}
TE = ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")
MODELS = {"klein": {"dit": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), "vae": ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors"), "flags": ["--vae-format", "flux2"], "steps": 4},
          "z": {"dit": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), "vae": ("unsloth/FLUX.1-schnell", "ae.safetensors"), "flags": [], "steps": 8}}
PROMPT = "A wooden sailing boat in a calm bay at sunset, small waves, warm light"
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as g:
        while (b := g.read(8 << 20)): h.update(b)
    return h.hexdigest()
def get(url, dst):
    if not dst.exists():
        subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-all-errors", "-o", f"{dst}.part", url], check = True, env = ENV, timeout = 1500); os.replace(f"{dst}.part", dst)
    return dst
def fetch(base, repo, name):
    d = W / "models" / (repo.split("/")[1] + "__" + Path(name).name); d.parent.mkdir(exist_ok = True); t = time.time(); get(f"{base}/{repo}/resolve/main/{name}", d)
    info = json.load(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{repo}/paths-info/main", data = json.dumps({"paths": [name]}).encode(), headers = {"Content-Type": "application/json", "User-Agent": "hubpin"}), timeout = 60))[0]
    if sha(d) != info["lfs"]["oid"]: raise RuntimeError(f"sha256 of {name} is wrong")
    say(f"{name} {d.stat().st_size / GIB:.2f} GiB in {time.time() - t:.0f} s, sha256 right"); return d
def sdk_dirs():
    base = Path(os.environ.get("ProgramFiles") or r"C:\Program Files") / "AMD" / "ROCm"; roots = [os.environ.get("HIP_PATH"), os.environ.get("ROCM_PATH"), *(sorted(map(str, base.iterdir()), reverse = True) if base.is_dir() else [])]
    return list(dict.fromkeys(str(Path(r) / "bin") for r in roots if r and (Path(r) / "bin" / "hipblas.dll").is_file() and (Path(r) / "bin" / "amdhip64_7.dll").is_file()))
class Server:
    def __init__(s, kind, model, exe, m, name):
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); s.port = k.getsockname()[1]
        c = MODELS[model]; d = W / "empty"; d.mkdir(exist_ok = True); e = dict(ENV); e["PATH"] = os.pathsep.join([str(exe.parent), *(R["sdk"] if kind == "rocm" else []), e.get("PATH", "")])
        s.cmd = [exe, "--diffusion-model", m[model, "dit"], "--vae", m[model, "vae"], "--llm", m["te"], "--listen-ip", "127.0.0.1", "--listen-port", s.port, "--lora-model-dir", d, "--hires-upscalers-dir", d, "--embd-dir", d, "--threads", "16", *c["flags"], "-v"]
        s.log = LOGS / f"{name}.log"; s.f = open(s.log, "wb"); s.q = subprocess.Popen([*map(str, s.cmd)], stdout = s.f, stderr = subprocess.STDOUT, env = e, cwd = str(exe.parent)); t = time.time()
        while time.time() - t < 240:
            if s.q.poll() is not None: return
            try: urllib.request.urlopen(f"http://127.0.0.1:{s.port}/v1/models", timeout = 5).read(); return
            except OSError: time.sleep(0.5)
    def draw(s, size, steps):
        b = json.dumps({"prompt": PROMPT, "width": size, "height": size, "steps": steps, "cfg_scale": 1.0, "seed": 42, "batch_size": 1}).encode()
        return base64.b64decode(json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.port}/sdapi/v1/txt2img", data = b, headers = {"Content-Type": "application/json"}), timeout = 420))["images"][0])
    def end(s):
        if s.q.poll() is None: s.q.kill()
        rc = s.q.wait(30); s.f.close(); return rc
    def tail(s, n = 14): return [x[-240:] for x in s.log.read_text("utf-8", "replace").replace("\r", "\n").splitlines()[-n:]]
def cell(name, kind, model, exe, m):
    r = {"cell": name, "pictures": [], "crashes": [], "starts": 0}; R["cells"].append(r); s = None; steps = MODELS[model]["steps"]; before = None; since = 0
    for rnd in range(a.rounds):
        for i, size in enumerate(map(int, a.sizes.split(","))):
            if (time.time() - T0) / 60 > a.budget: r["cut"] = "time"; break
            if s is None:
                s = Server(kind, model, exe, m, f"{name}_{r['starts']}"); r["starts"] += 1; r.setdefault("cmd", " ".join(Path(str(x)).name if os.sep in str(x) else str(x) for x in s.cmd)); before, since = None, 0
            t = time.time(); x = {"round": rnd, "i": i, "size": size, "before": before, "since_start": since}
            try: b = s.draw(size, steps); x.update(s = round(time.time() - t, 2), sha = hashlib.sha256(b).hexdigest()[:12]); (LOGS / f"{name}_{size}.png").write_bytes(b); before = size; since += 1
            except Exception as err:
                time.sleep(2); rc = s.q.poll(); x.update(error = repr(err)[:160], rc = None if rc is None else hex(rc & 0xFFFFFFFF), s = round(time.time() - t, 2)); r["crashes"].append({**x, "tail": s.tail()}); s.end(); s = None
                if r["starts"] >= 6: r["pictures"].append(x); r["cut"] = "six starts"; save(); return
            r["pictures"].append(x); save(); say(name, json.dumps(x))
    if s: r["first_lines"] = [l for l in s.log.read_text("utf-8", "replace").splitlines() if re.search(r"version:|ROCm|ggml_vulkan: 0|HIP|flash", l)][:8]; r["rc_at_end"] = s.q.poll(); s.end()
    save()
try:
    R["sdk"] = sdk_dirs(); say("HIP SDK", R["sdk"]); exes = {}
    for k in dict.fromkeys(c.split("-")[0] for c in a.cells.split(",")):
        d = W / k; z = get(ZIPS[k], W / f"{k}.zip"); R.setdefault("zip_sha256", {})[k] = sha(z)
        if not d.exists(): zipfile.ZipFile(z).extractall(d)
        exes[k] = next(x for x in d.rglob("sd-server.exe"))
    import hubpin; base = hubpin.start(); m = {"te": fetch(base, *TE)}
    for q in dict.fromkeys(c.split("-")[1] for c in a.cells.split(",")): m[q, "dit"] = fetch(base, *MODELS[q]["dit"]); m[q, "vae"] = fetch(base, *MODELS[q]["vae"])
    R["fetch_s"] = round(time.time() - T0); save()
    for i, c in enumerate(a.cells.split(",")): k, q = c.split("-"); cell(f"{i}-{c}", k, q, exes[k], m)
    R["done"] = True
except Exception as x: import traceback; R["error"] = traceback.format_exc()[-1500:]; print(R["error"], flush = True)
save(); shutil.rmtree(W, ignore_errors = True)
