#!/usr/bin/env python3
"""How much shared memory a Vulkan program may really use on an integrated Radeon under Windows. A HIP program loses the GPU past about 0.66 of the shared part. Starts one engine after the other (about 15 GiB each,
everything on the GPU) and has every one of them draw the same picture again after each start: same pixels = the memory is really there. Head state only."""
import argparse, base64, hashlib, json, os, shutil, socket, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "r30v"))
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); p.add_argument("--servers", type = int, default = 6); p.add_argument("--keep-ram", type = int, default = 9000)
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); R = {"state": a.state, "args": vars(a), "rounds": []}
def save(): out.parent.mkdir(parents = True, exist_ok = True); out.write_text(json.dumps(R, indent = 1), encoding = "utf-8")
save()
if a.state != "head": sys.exit(0)
T0 = time.time(); W = Path(os.environ.get("AMD_CI_WORK") or os.environ.get("RUNNER_TEMP") or out.parent).resolve() / "r30v_work"; W.mkdir(parents = True, exist_ok = True); LOGS = out.parent / "r30v_logs"; LOGS.mkdir(parents = True, exist_ok = True)
import winmem; C = winmem.Counters(W / "typeperf.log")
ZIP = "https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-u9a9d80d/sd-master-982-0518b34-u9a9d80d-bin-win-vulkan-x64.zip"
FILES = {"dit": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-BF16.gguf"), "te": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), "vae": ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors")}
ENV = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
def say(*x): print(f"[{time.time() - T0:5.0f}s]", *x, flush = True)
def get(url, dst): subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-all-errors", "-o", str(dst), url], check = True, env = ENV, timeout = 1500); return dst
def fetch(base, repo, name):
    d = W / Path(name).name; t = time.time()
    try: get(f"{base}/{repo}/resolve/main/{name}", d)
    except Exception: get(f"https://huggingface.co/{repo}/resolve/main/{name}", d)
    h = hashlib.sha256()
    with open(d, "rb") as g:
        while (b := g.read(8 << 20)): h.update(b)
    info = json.load(urllib.request.urlopen(urllib.request.Request(f"https://huggingface.co/api/models/{repo}/paths-info/main", data = json.dumps({"paths": [name]}).encode(), headers = {"Content-Type": "application/json", "User-Agent": "hubpin"}), timeout = 60))[0]
    if h.hexdigest() != info["lfs"]["oid"]: raise RuntimeError(f"sha256 of {name} is wrong")
    say(name, round(d.stat().st_size / 2**30, 2), "GiB in", round(time.time() - t), "s"); return d
class Server:
    def __init__(s, n, exe, m):
        with socket.socket() as k: k.bind(("127.0.0.1", 0)); s.port = k.getsockname()[1]
        d = W / "empty"; d.mkdir(exist_ok = True); cmd = [exe, "--diffusion-model", m["dit"], "--vae", m["vae"], "--llm", m["te"], "--listen-ip", "127.0.0.1", "--listen-port", s.port, "--lora-model-dir", d, "--hires-upscalers-dir", d, "--embd-dir", d, "--threads", "16", "--vae-format", "flux2", "--diffusion-fa", "--backend", "diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0", "-v"]
        s.log = LOGS / f"server_{n}.log"; s.f = open(s.log, "wb"); s.q = subprocess.Popen([*map(str, cmd)], stdout = s.f, stderr = subprocess.STDOUT, env = ENV, cwd = str(exe.parent)); t = time.time()
        while time.time() - t < 240 and s.q.poll() is None:
            try: urllib.request.urlopen(f"http://127.0.0.1:{s.port}/v1/models", timeout = 5).read(); return
            except OSError: time.sleep(0.5)
    def draw(s):
        b = json.dumps({"prompt": "A wooden sailing boat in a calm bay at sunset, small waves, warm light", "width": 1024, "height": 1024, "steps": 4, "cfg_scale": 1.0, "seed": 42, "batch_size": 1}).encode()
        return base64.b64decode(json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{s.port}/sdapi/v1/txt2img", data = b, headers = {"Content-Type": "application/json"}), timeout = 420))["images"][0])
servers = []
try:
    time.sleep(3); g = (C.rows() or [(0, {})])[-1][1]; used = int((g.get("Shared Usage", 0) + g.get("Dedicated Usage", 0)) / winmem.MIB); R["start"] = {"adapter": used, "mem": winmem.mem()}; say("start", R["start"])
    if used > 3000: raise RuntimeError(f"another program uses {used} MiB of the GPU here: this test would disturb it")
    d = W / "vulkan"; zipfile.ZipFile(get(ZIP, W / "v.zip")).extractall(d); exe = next(d.rglob("sd-server.exe")); import hubpin; base = hubpin.start(); m = {k: fetch(base, *v) for k, v in FILES.items()}; save()
    for n in range(1, a.servers + 1):
        if winmem.mem()[0] < 17000 + a.keep_ram: R["stopped"] = f"only {winmem.mem()[0]} MiB of RAM left before engine {n}"; say(R["stopped"]); break
        t = time.time(); servers.append(Server(n, exe, m)); row = {"engines": n, "pictures": []}; R["rounds"].append(row)
        for i, s in enumerate(servers, 1):
            t1 = time.time(); x = {"engine": i}; row["pictures"].append(x)
            try: b = s.draw(); x.update(s = round(time.time() - t1, 1), sha = hashlib.sha256(b).hexdigest()[:12]); (LOGS / f"n{n}_e{i}.png").write_bytes(b)
            except Exception as e: time.sleep(2); rc = s.q.poll(); x.update(error = repr(e)[:200], rc = None if rc is None else hex(rc & 0xFFFFFFFF), tail = s.log.read_text("utf-8", "replace").splitlines()[-12:])
        time.sleep(1.5); row.update(C.between(t, time.time())); row["mem"] = winmem.mem(); row["alive"] = [s.q.poll() is None for s in servers]; say(json.dumps(row)[:900]); save()
        if any("error" in x for x in row["pictures"]): R["stopped"] = f"failed with {n} engines"; break
    R["fit"] = [l[-200:] for s in servers for l in s.log.read_text("utf-8", "replace").splitlines() if "auto-fit" in l or "Vulkan0 " in l][:20]; R["done"] = True
except Exception: import traceback; R["error"] = traceback.format_exc()[-1500:]; print(R["error"], flush = True)
for s in servers:
    if s.q.poll() is None: s.q.kill()
C.stop(); R["min"] = round((time.time() - T0) / 60, 1); save(); time.sleep(3); shutil.rmtree(W, ignore_errors = True)
