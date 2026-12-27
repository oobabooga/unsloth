#!/usr/bin/env python3
"""How much memory the Vulkan engine takes above the weights that stay on the card: FLUX.2 klein and Z-Image-Turbo, 1024 and 2048 px, with 0, 1 and 2 reference pictures. Per process, from the kernel's own table."""
import argparse, json, os, re, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r32nm"
p = argparse.ArgumentParser(); p.add_argument("--state"); p.add_argument("--checkout"); p.add_argument("--out"); a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "runs": []}; O = out.parent / "r32nm"; O.mkdir(parents = True, exist_ok = True)
tmp = Path(os.environ.get("R32NM_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r32nm"; tmp.mkdir(parents = True, exist_ok = True)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
TAG = "master-982-0518b34-ua1f8282"; URL = f"https://github.com/unslothai/stable-diffusion.cpp/releases/download/{TAG}/sd-{TAG}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"
FILES = {"klein": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), "te": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), "vae2": ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors"), "turbo": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), "vae1": ("unsloth/FLUX.1-schnell", "ae.safetensors")}
def fetch(k):
    repo, f = FILES[k]; hit = lambda: next(iter(sorted((tmp / "hf/hub" / ("models--" + repo.replace("/", "--"))).glob(f"snapshots/*/{f}"))), None)
    for i in range(3):
        if hit(): return hit()
        subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "25"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True)
    if hit(): return hit()
    raise RuntimeError(f"no file {k}")
def gpu_mib(pid):
    seen = {}
    try:
        for f in Path(f"/proc/{pid}/fdinfo").iterdir():
            try: t = f.read_text()
            except OSError: continue
            c = re.search(r"drm-client-id:\s*(\d+)", t)
            if c: seen[c[1]] = {k: int(v) for k, v in re.findall(r"drm-(?:memory|resident)-(vram|gtt):\s*(\d+) KiB", t)}
    except OSError: pass
    return sum(sum(x.values()) for x in seen.values()) >> 10
def run(name, model, px, refs, off = False, extra = (), env2 = {}):
    x = {"name": name}; r["runs"].append(x)
    try:
        k = model == "klein"; dit, vae = fetch(model), fetch("vae2" if k else "vae1"); x["weights_mib"] = (dit.stat().st_size + vae.stat().st_size) >> 20
        cmd = [str(CLI), "--diffusion-model", str(dit), "--vae", str(vae), "--llm", str(fetch("te")), "-p", "Put the red vase from image 2 beside the door, photo" if refs else "A wooden sailing boat in a calm bay at sunset, photo", "-W", str(px), "-H", str(px), "--seed", "9", "--steps", "4", "--cfg-scale", "1", *(["--offload-to-cpu", "--clip-on-cpu"] if off else ["--clip-on-cpu", "--params-backend", "te=cpu"]), "--diffusion-fa", "--vae-tiling", "--vae-tile-size", "2048" if k else "1024", *(["--vae-format", "flux2"] if k else []), *extra, "-o", str(O / f"{name}.png"), "-v"]
        for f in ("street.jpg", "door.jpg")[:refs]: cmd += ["-r", str(H / f)]
        t = time.time(); log = open(O / f"{name}.log", "w"); q = subprocess.Popen(cmd, env = {**env, **env2, "LD_LIBRARY_PATH": str(CLI.parent)}, stdout = log, stderr = subprocess.STDOUT); top, hist = 0, []
        while q.poll() is None:
            m = gpu_mib(q.pid); top = max(top, m); hist.append(m); time.sleep(0.02)
            if time.time() - t > 900: q.kill()
        s = (O / f"{name}.log").read_text(errors = "replace"); x.update(rc = q.returncode, s = round(time.time() - t, 1), peak_mib = top, above_mib = top - x["weights_mib"], samples = len(hist), curve = hist[:: max(1, len(hist) // 60)], buffers = [l.strip()[-200:] for l in s.splitlines() if "compute buffer" in l or "params backend buffer" in l][:14], refs_read = [l.strip()[-160:] for l in s.splitlines() if "ref" in l.lower() and re.search(r"\d+\s?x\s?\d+", l)][:6], picture = (O / f"{name}.png").exists())
        if q.returncode: x["tail"] = s[-900:]
    except Exception as e: x["error"] = repr(e)[:900]
    print(json.dumps({k: v for k, v in x.items() if k != "curve"})[:900], flush = True); save()
try:
    if a.state == "head":
        d = tmp / "engine"; subprocess.run(["curl", "-fsSL", "--retry", "5", "-o", str(tmp / "e.zip"), URL], check = True); subprocess.run([sys.executable, "-m", "zipfile", "-e", str(tmp / "e.zip"), str(d)], check = True); CLI = next(d.rglob("sd-cli")); CLI.chmod(0o755)
        for refs in (0, 1, 2):
            for px in (1024, 2048): run(f"klein_{px}_{refs}", "klein", px, refs)
        run("klein_2048_2_again", "klein", 2048, 2); run("klein_2048_2_offload", "klein", 2048, 2, off = True); run("klein_2048_2_nocoop", "klein", 2048, 2, env2 = {"GGML_VK_DISABLE_COOPMAT": "1"}); run("turbo_1024_0", "turbo", 1024, 0); run("turbo_2048_0", "turbo", 2048, 0)
except Exception as e: r["error"] = repr(e)[:900]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], r.get("error"))
