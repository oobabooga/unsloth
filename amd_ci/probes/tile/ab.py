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
for a in ("base", "head2"):
    if not (W / a / "sd-cli").exists():
        f = W / f"{a}.tgz"; fetch(f"https://github.com/danielhanchen/sd-cpp-staging/releases/download/r18w-bins/vk_{a}.tar.gz", f); (W / a).mkdir(exist_ok=True); tarfile.open(f).extractall(W / a, filter="data")
def dl(r, f):
    p = subprocess.run([PY, "-c", "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2]))", r, f], capture_output=True, text=True, env={**os.environ, "HF_HOME": str(W / "hf"), "HF_HUB_CACHE": str(W / "hf/hub"), "HF_XET_CACHE": str(W / "hf/xet"), "HF_ASSETS_CACHE": str(W / "hf/assets")}); assert p.returncode == 0, p.stderr[-800:]; return p.stdout.strip().splitlines()[-1]
M = {"klein3": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", "unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors", "unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"),
     "zimage": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", "unsloth/FLUX.1-schnell", "ae.safetensors", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")}
P = {"fox": "a red fox in the snow at sunset, pine trees, detailed fur", "room": "a cosy living room with a green armchair, a bookshelf and a big window, warm light"}
R = []
def run(m, d, arm, pic, tag, *x, env=None, PX="1024"):
    n = f"{m}_{d}_{pic}{PX}_{tag}_{arm}"; f = OUT / f"{n}.png"; a = [str(W / arm / "sd-cli"), "--diffusion-model", F[m][0], "--vae", F[m][1], "--llm", F[m][2], "--diffusion-fa", "-p", P[pic], "-W", PX, "-H", PX, "--seed", "42", "--steps", "4", "--cfg-scale", "1", "-o", str(f), "-v", *(["--vae-on-cpu"] if d == "cpu" else []), *x]
    t = time.time(); L = open(OUT / f"{n}.log", "w"); p = subprocess.Popen(a, stdout=L, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}); _, st, ru = os.wait4(p.pid, 0); L.close(); s = (OUT / f"{n}.log").read_text(errors="replace")
    g = lambda q: (re.findall(q, s) or [None])[-1]  # noqa: E731
    r = dict(px=int(PX), m=m, dev=d, arm=arm, pic=pic, tag=tag, rc=os.waitstatus_to_exitcode(st), s=round(time.time() - t, 1), decode=float(g(r"vae decode graph completed, taking ([\d.]+)s") or 0), tiles=g(r"processing (\d+) tiles"), rss_mb=ru.ru_maxrss >> 10, buf=[re.findall(r"size: +([\d.]+ ?MB\(\w+\) on \w+)", z) for z in s.splitlines() if "vae" in z.lower() and "compute buffer" in z.lower()], vulkan="ggml_vulkan: 0 =" in s, warn=[z[-160:] for z in s.splitlines() if "no shared norm" in z], sha=hashlib.sha256(subprocess.run([PY, "-c", "import sys; from PIL import Image; sys.stdout.buffer.write(Image.open(sys.argv[1]).convert('RGB').tobytes())", f], capture_output=True).stdout).hexdigest()[:12] if f.exists() else None)
    R.append(r); (OUT / "ab.json").write_text(json.dumps(R)); print("RUN", json.dumps(r), flush=True)
F = {m: (dl(*x[:2]), dl(*x[2:4]), dl(*x[4:])) for m, x in M.items()}; T = lambda n: ["--vae-tiling", "--vae-tile-size", str(n)]  # noqa: E731
for m in M:   # today's 512 px tiles on the old build against 256 px tiles on the new one, attention of the early layers in 128 / 32 / 8 pieces; p = plain two passes
    for d in ("cpu", "vulkan"):
        run(m, d, "head2", "fox", "warm", *T(256)); H = [("base", 512, "t512", {}), *(("head2", 256, f"c{c}", {"TEST_CHUNKS": str(c)}) for c in (128, 32)), ("head2", 256, "p", {"SD_TILE_SHARED_NORM": "2"}), ("head2", 0, "t0", {})]
        for k in range(3):
            for a, n, g, e in (H if k != 1 else H[::-1]): run(m, d, a, "fox", f"{g}_{k}", *(T(n) if n else []), env=e)
        run(m, d, "base", "fox", "t0_9"); run(m, d, "head2", "room", "t0_0"); run(m, d, "head2", "room", "c128_0", *T(256))
for m in M:   # larger pictures: with 256 px tiles the early layers no longer fit beside a tile and must stay in the tiles
    for px in ("1536", "2048"):
        run(m, "vulkan", "head2", "fox", "t0_0", PX=px)
        for a in ("base", "head2"): run(m, "vulkan", a, "fox", "t256_0", *T(256), PX=px)
        run(m, "vulkan", "head2", "fox", "t512_0", *T(512), PX=px)
run("klein3", "cpu", "head2", "fox", "t0_0", PX="1536"); run("klein3", "cpu", "head2", "fox", "t256_0", *T(256), PX="1536")
C = r'''
import glob, json, sys, numpy as np; from PIL import Image
o = sys.argv[1]; L = lambda n: np.asarray(Image.open(f"{o}/{n}.png").convert("RGB")).astype(float)
for w in sorted(glob.glob(o + "/*_t0_0_*.png")):
    k = w.split("/")[-1].split("_t0_0_")[0]; a = np.asarray(Image.open(w).convert("RGB")).astype(float)
    for f in sorted(glob.glob(f"{o}/{k}_[tcp]*.png")):
        d = L(f.split("/")[-1][:-4]) - a; t = f.split("/")[-1][len(k) + 1:-4]
        h, v = d.shape[:2]; q = d[:h // 32 * 32, :v // 32 * 32].reshape(h // 32, 32, v // 32, 32, 3).mean((1, 3)); p = lambda e: 99.0 if not (e ** 2).any() else round(float(10 * np.log10(65025 / (e ** 2).mean())), 2)
        print("CMP", json.dumps(dict(k=k, t=t, psnr=p(d), colour=p(q), mean=d.mean((0, 1)).round(2).tolist(), worst=round(float(abs(q).max()), 2), equal=not d.any())), flush=True)
'''
x = subprocess.run([PY, "-c", C, OUT], capture_output=True, text=True); print(x.stdout, x.stderr[-500:]); (OUT / "cmp.txt").write_text(x.stdout)

