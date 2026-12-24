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
U = {"old": "https://github.com/unslothai/stable-diffusion.cpp/releases/download/master-982-0518b34-u8eda82b/sd-master-982-0518b34-u8eda82b-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip", "new": "https://github.com/danielhanchen/sd-cpp-staging/releases/download/pinb-bins/eng_vk.tar.gz"}
for a, u in U.items():
    if not (W / a).exists():
        f = W / u.rsplit("/", 1)[1]; fetch(u, f); (W / a).mkdir()
        if f.suffix == ".zip": subprocess.run(["unzip", "-q", f, "-d", W / a], check=True)
        else: tarfile.open(f).extractall(W / a, filter="data")
CLI = {a: next(p for p in (W / a).rglob("sd-cli") if p.is_file()) for a in U}
for c in CLI.values(): c.chmod(0o755)
def dl(r, f):
    p = subprocess.run([PY, "-c", "import sys; from huggingface_hub import hf_hub_download as d; print(d(sys.argv[1], sys.argv[2]))", r, f], capture_output=True, text=True, env={**os.environ, "HF_HOME": str(W / "hf"), "HF_HUB_CACHE": str(W / "hf/hub"), "HF_XET_CACHE": str(W / "hf/xet"), "HF_ASSETS_CACHE": str(W / "hf/assets")}); assert p.returncode == 0, p.stderr[-800:]; return p.stdout.strip().splitlines()[-1]
M = {"klein3": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf", "unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors", "unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"),
     "zimage": ("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf", "unsloth/FLUX.1-schnell", "ae.safetensors", "unsloth/Qwen3-4B-GGUF", "Qwen3-4B-Q4_K_M.gguf")}
P = {"fox": "a red fox in the snow at sunset, pine trees, detailed fur", "room": "a cosy living room with a green armchair, a bookshelf and a big window, warm light"}
R = []
def run(m, d, arm, pic, tag, *x, env=None, PX="1024", H=None, D=None):
    H = H or PX; n = f"{m}_{d}_{pic}{PX}x{H}_{tag}_{arm}"; f = OUT / f"{n}.png"; a = [str(CLI[arm]), "--diffusion-model", F[m][0], "--vae", F[m][1], "--llm", F[m][2], "--diffusion-fa", "-p", P[pic], "-W", PX, "-H", H, "--seed", "42", "--steps", "4", "--cfg-scale", "1", "-o", str(f), "-v", *(["--vae-on-cpu"] if d == "cpu" else []), *x]
    t = time.time(); L = open(OUT / f"{n}.log", "w"); p = subprocess.Popen(a, stdout=L, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}); _, st, ru = os.wait4(p.pid, 0); L.close(); s = (OUT / f"{n}.log").read_text(errors="replace")
    g = lambda q: (re.findall(q, s) or [None])[-1]  # noqa: E731
    r = dict(size=f"{PX}x{H}", m=m, dev=d, arm=arm, pic=pic, tag=tag, rc=os.waitstatus_to_exitcode(st), s=round(time.time() - t, 1), decode=float(g(r"vae decode graph completed, taking ([\d.]+)s") or 0), tiles=g(r"processing (\d+) tiles"), rss_mb=ru.ru_maxrss >> 10, buf=[re.findall(r"size: +([\d.]+ ?MB\(\w+\) on \w+)", z) for z in s.splitlines() if "vae" in z.lower() and "compute buffer" in z.lower()], vulkan="ggml_vulkan: 0 =" in s, warn=[z[-160:] for z in s.splitlines() if "no shared norm" in z], sha=hashlib.sha256(subprocess.run([PY, "-c", "import sys; from PIL import Image; sys.stdout.buffer.write(Image.open(sys.argv[1]).convert('RGB').tobytes())", f], capture_output=True).stdout).hexdigest()[:12] if f.exists() else None)
    R.append(r); (OUT / "ab.json").write_text(json.dumps(R)); print("RUN", json.dumps(r), flush=True)
F = {m: (dl(*x[:2]), dl(*x[2:4]), dl(*x[4:])) for m, x in M.items()}
def cell(m, d, w, h, arms, reps, *x, pic="fox"):   # arms: (engine, tile), tile 0 = whole; mirrored order, one unmeasured run first
    run(m, d, "new", pic, "warm", *T(arms[0][1]), *x, PX=str(w), H=str(h))
    for k in range(reps):
        for a, t in (arms if k % 2 == 0 else arms[::-1]): run(m, d, a, pic, f"t{t}_{k}", *(T(t) if t else []), *x, PX=str(w), H=str(h))
T = lambda n: ["--vae-tiling", "--vae-tile-size", str(n).split("@")[0], *(["--vae-tile-overlap", str(n).split("@")[1]] if "@" in str(n) else [])]  # noqa: E731
P["edit"] = "make it night, with a full moon and stars"; P["i2i"] = "a red fox in the snow at night, full moon, pine trees, detailed fur"
run("klein3", "vulkan", "new", "fox", "ref"); ref = str(OUT / "klein3_vulkan_fox1024x1024_ref_new.png")
X = [("old", 1024), ("new", 0), ("new", "1536x384"), ("new", "1536x576@0.16667"), ("new", "1536x640")]
cell("klein3", "cpu", 1536, 1536, X[:-1] + [("old", 768)], 2)
cell("klein3", "vulkan", 1536, 1536, X, 2)
Y = [("old", 512), ("new", 0), ("new", 512), ("new", "1024x256")]
cell("zimage", "vulkan", 1024, 1024, Y, 1, "-i", ref, "--strength", "0.6", pic="i2i")
cell("klein3", "vulkan", 1024, 1024, Y, 1, "-i", ref, "--strength", "0.6", pic="i2i")
cell("klein3", "cpu", 1024, 1024, Y, 2, "-r", ref, pic="edit")
cell("klein3", "vulkan", 1024, 1024, Y, 1, "-r", ref, pic="edit")
cell("klein3", "cpu", 1024, 1024, [("old", 512), ("new", 0), ("new", "1024x256")], 2)
cell("zimage", "cpu", 1536, 1536, X[:-1], 1)
cell("klein3", "vulkan", 2048, 2048, [("old", 1024), ("new", 0), ("new", "2048x512"), ("new", "2048x464@0.14655")], 1)
C = r'''
import glob, json, sys, numpy as np; from PIL import Image
o = sys.argv[1]; L = lambda n: np.asarray(Image.open(f"{o}/{n}.png").convert("RGB")).astype(float)
for w in sorted(glob.glob(o + "/*_t0_0_new.png")):
    k = w.split("/")[-1].split("_t0_0_")[0]; a = np.asarray(Image.open(w).convert("RGB")).astype(float)
    for f in sorted(glob.glob(f"{o}/{k}_t*.png")):
        d = L(f.split("/")[-1][:-4]) - a; t = f.split("/")[-1][len(k) + 1:-4]
        h, v = d.shape[:2]; q = d[:h // 32 * 32, :v // 32 * 32].reshape(h // 32, 32, v // 32, 32, 3).mean((1, 3)); p = lambda e: 99.0 if not (e ** 2).any() else round(float(10 * np.log10(65025 / (e ** 2).mean())), 2)
        print("CMP", json.dumps(dict(k=k, t=t, psnr=p(d), colour=p(q), mean=d.mean((0, 1)).round(2).tolist(), worst=round(float(abs(q).max()), 2), equal=not d.any())), flush=True)
'''
x = subprocess.run([PY, "-c", C, OUT], capture_output=True, text=True); print(x.stdout, x.stderr[-500:]); (OUT / "cmp.txt").write_text(x.stdout)

