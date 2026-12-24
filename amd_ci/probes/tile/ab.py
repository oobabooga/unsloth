"""Engine only: the same picture decoded whole and in tiles, base build against the change. Models FLUX.3 klein (FLUX.2 VAE) and Z-Image (FLUX.1 VAE); VAE on Vulkan and on the CPU."""
import hashlib, json, os, re, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path
W = Path(os.environ["W"]); OUT = Path(os.environ["ART"]); W.mkdir(parents=True, exist_ok=True); OUT.mkdir(parents=True, exist_ok=True); PX = os.environ.get("PX", "1024")
V = W / "v"; PY = V / "bin/python"
if not PY.exists(): subprocess.run([sys.executable, "-m", "venv", V], check=True); subprocess.run([PY, "-m", "pip", "install", "-q", "numpy", "pillow", "huggingface_hub", "hf_xet"], check=True)
def fetch(u, f):   # the builds may still be running
    for i in range(80):
        try: urllib.request.urlretrieve(u, f); return
        except Exception as e: print("not there yet", a, repr(e)[:80], flush=True); time.sleep(30)  # noqa: BLE001
    raise SystemExit("no build")
for a in ("base", "tile"):
    if not (W / a / "sd-cli").exists():
        f = W / f"{a}.tgz"; fetch(f"https://github.com/danielhanchen/sd-cpp-staging/releases/download/r18w-bins/vk_{a}.tar.gz", f); (W / a).mkdir(exist_ok=True); tarfile.open(f).extractall(W / a, filter="data")
def dl(r, f):
    p = subprocess.run([PY, "-c", "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2]))", r, f], capture_output=True, text=True, env={**os.environ, "HF_HOME": str(W / "hf"), "HF_HUB_CACHE": str(W / "hf/hub"), "HF_XET_CACHE": str(W / "hf/xet"), "HF_ASSETS_CACHE": str(W / "hf/assets")}); assert p.returncode == 0, p.stderr[-800:]; return p.stdout.strip().splitlines()[-1]
M = {"klein3": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", "unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors", "unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"),
     "zimage": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", "unsloth/FLUX.1-schnell", "ae.safetensors", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")}
P = {"fox": "a red fox in the snow at sunset, pine trees, detailed fur", "room": "a cosy living room with a green armchair, a bookshelf and a big window, warm light"}
R = []
def run(m, d, arm, pic, tag, *x, env=None):
    n = f"{m}_{d}_{pic}_{tag}_{arm}"; f = OUT / f"{n}.png"; a = [str(W / arm / "sd-cli"), "--diffusion-model", F[m][0], "--vae", F[m][1], "--llm", F[m][2], "--diffusion-fa", "-p", P[pic], "-W", PX, "-H", PX, "--seed", "42", "--steps", "4", "--cfg-scale", "1", "-o", str(f), "-v", *(["--vae-on-cpu"] if d == "cpu" else []), *x]
    t = time.time(); L = open(OUT / f"{n}.log", "w"); p = subprocess.Popen(a, stdout=L, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}); _, st, ru = os.wait4(p.pid, 0); L.close(); s = (OUT / f"{n}.log").read_text(errors="replace")
    g = lambda q: (re.findall(q, s) or [None])[-1]  # noqa: E731
    r = dict(m=m, dev=d, arm=arm, pic=pic, tag=tag, rc=os.waitstatus_to_exitcode(st), s=round(time.time() - t, 1), decode=float(g(r"vae decode graph completed, taking ([\d.]+)s") or 0), tiles=g(r"processing (\d+) tiles"), rss_mb=ru.ru_maxrss >> 10, buf=[z[-150:] for z in s.splitlines() if "vae" in z.lower() and "compute buffer" in z.lower()][-1:], vulkan="ggml_vulkan: 0 =" in s, warn=[z[-160:] for z in s.splitlines() if "no shared norm" in z], sha=hashlib.sha256(subprocess.run([PY, "-c", "import sys; from PIL import Image; sys.stdout.buffer.write(Image.open(sys.argv[1]).convert('RGB').tobytes())", f], capture_output=True).stdout).hexdigest()[:12] if f.exists() else None)
    R.append(r); (OUT / "ab.json").write_text(json.dumps(R)); print("RUN", json.dumps(r), flush=True)
F = {m: (dl(*x[:2]), dl(*x[2:4]), dl(*x[4:])) for m, x in M.items()}; T = lambda n: ["--vae-tiling", "--vae-tile-size", str(n)]  # noqa: E731
for m in M:
    for d in ("vulkan", "cpu"):
        for pic in P:
            for arm in ("base", "tile"): run(m, d, arm, pic, "whole")
            for k, arm in enumerate(("base", "tile", "tile", "base", "base", "tile") if pic == "fox" else ("base", "tile")): run(m, d, arm, pic, f"t256_{k}", *T(256))
            for k, arm in enumerate(("base", "tile", "tile", "base")): run(m, d, arm, pic, f"t512_{k}", *T(512)) if pic == "fox" or k < 2 else None
C = r'''
import glob, json, sys, numpy as np; from PIL import Image
o = sys.argv[1]; L = lambda n: np.asarray(Image.open(f"{o}/{n}.png").convert("RGB")).astype(float)
for w in sorted(glob.glob(o + "/*_whole_base.png")):
    k = w.split("/")[-1][:-len("_whole_base.png")]; a = L(k + "_whole_base")
    for t in ("whole_tile", "t256_0_base", "t256_1_tile", "t512_0_base", "t512_1_tile"):
        try: d = L(f"{k}_{t}") - a
        except Exception as e: print("CMP", k, t, repr(e)[:80]); continue
        h, v = d.shape[:2]; q = d[:h // 32 * 32, :v // 32 * 32].reshape(h // 32, 32, v // 32, 32, 3).mean((1, 3)); p = lambda e: 99.0 if not (e ** 2).any() else round(float(10 * np.log10(65025 / (e ** 2).mean())), 2)
        print("CMP", json.dumps(dict(k=k, t=t, psnr=p(d), colour=p(q), mean=d.mean((0, 1)).round(2).tolist(), worst=round(float(abs(q).max()), 2), equal=not d.any())), flush=True)
'''
x = subprocess.run([PY, "-c", C, OUT], capture_output=True, text=True); print(x.stdout, x.stderr[-500:]); (OUT / "cmp.txt").write_text(x.stdout)
