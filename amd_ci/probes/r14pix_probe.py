#!/usr/bin/env python3
"""stable-diffusion.cpp CPU engine: pictures and operator error with the AVX2 (haswell) against the AVX-512 (zen4) library. CPU only, base state only."""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, time, traceback, urllib.request, venv
from pathlib import Path
ME = Path(__file__).resolve().parent; SHA = "72205d86252d029d72924f2b59c0d8b1ad8498abadd7b7986c10d41e9af42f9b"; HF = "https://huggingface.co/"
PR = {42: "a red fox sitting in fresh snow at dawn, detailed fur, soft golden light, 35mm photo", 43: "a cozy reading nook with a green armchair, a tall bookshelf and a window with rain, warm lamp light", 44: "a busy night market street in the rain, neon signs, reflections on wet pavement, people with umbrellas"}
SD = ["-m", "Comfy-Org/stable-diffusion-v1-5-archive:v1-5-pruned-emaonly-fp16.safetensors", "--steps", "20", "--cfg-scale", "7", "--type"]
MODELS = {"sd15-f16": SD + ["f16"], "sd15-q8_0": SD + ["q8_0"], "sd15-q3_K": SD + ["q3_K"],
 "klein-Q4_K_M": ["--diffusion-model", "unsloth/flux-3-image-klein-GGUF:flux-3-image-klein-Q4_K_M.gguf", "--llm", "unsloth/Qwen3-VL-4B-Instruct-GGUF:Qwen3-VL-4B-Instruct-Q8_0.gguf", "--vae", "unsloth/flux-3-image-klein-FP8:vae/diffusion_pytorch_model.safetensors", "--cfg-scale", "1", "--steps", "16", "--flow-shift", "16", "--mmap"],
 "zimage-Q4_K_M": ["--diffusion-model", "unsloth/Z-Image-Turbo-GGUF:z-image-turbo-Q4_K_M.gguf", "--llm", "unsloth/Qwen3-4B-GGUF:Qwen3-4B-BF16.gguf", "--vae", "unsloth/FLUX.1-schnell:ae.safetensors", "--cfg-scale", "1", "--steps", "8", "--mmap"],
 "qwen21-Q4_K_M": ["--diffusion-model", "unsloth/Qwen-Image-2.1-Turbo-GGUF:qwen-image-2.1-turbo-Q4_K_M.gguf", "--llm", "unsloth/Qwen3-VL-8B-Instruct-GGUF:Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf", "--vae", "unsloth/Qwen-Image-2.1-FP8:vae/qwen_image_2.1_vae_bf16.safetensors", "--cfg-scale", "1", "--steps", "8", "--mmap"]}
SCORE = '''import sys, re, numpy as np, torch, lpips
from pathlib import Path
from PIL import Image
L = lpips.LPIPS(net="alex", verbose=False); A = lambda p: np.asarray(Image.open(p).convert("RGB")).astype("float32"); T = lambda x: torch.from_numpy(x / 127.5 - 1).permute(2, 0, 1)[None]; R = {}
for f in sorted(Path(sys.argv[1]).glob("*_haswell_*.png")):
    a, b = A(f), A(str(f).replace("_haswell_", "_zen4_")); e = float(((a - b) ** 2).mean()); m = f.name.split("_haswell_")[0]; R.setdefault(m, []).append((float(L(T(a), T(b))), 99 if e == 0 else 10 * np.log10(65025 / e)))
for m, v in R.items(): print("Z LPIPS", m, "mean %.4f" % (sum(x[0] for x in v) / len(v)), ["%.4f" % x[0] for x in v], "PSNR", ["%.1f" % x[1] for x in v])
'''
def main():
    p = argparse.ArgumentParser(); [p.add_argument(x, required=True) for x in ("--state", "--checkout", "--out")]
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state, "sum": []}
    if a.state != "base": rec["note"] = "all work is in the base state"; out.write_text(json.dumps(rec)); return 0
    W = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "r14pix"; W.mkdir(parents=True, exist_ok=True); M = W / "m"; M.mkdir(exist_ok=True); O = out.parent / "pix"; O.mkdir(exist_ok=True); env = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
    def say(x): rec["sum"].append(x); print(x, flush=True); out.write_text(json.dumps(rec, indent=1))
    try:
        k = W / "cpukit.tgz"; urllib.request.urlretrieve("https://github.com/danielhanchen/sd-cpp-staging/releases/download/win5-test/cpukit.tgz", k); assert hashlib.sha256(k.read_bytes()).hexdigest() == SHA
        tarfile.open(k).extractall(W / "kit", filter="data"); B = next(x for x in (W / "kit").rglob("bin") if x.is_dir()); D = {}
        for lib in ("haswell", "zen4"):
            d = D[lib] = W / lib; shutil.copytree(B, d, symlinks=True); [f.unlink() for f in d.glob("libggml-cpu-*.so") if f.name != f"libggml-cpu-{lib}.so"]; shutil.copy(ME / "mmbench", d); os.chmod(d / "mmbench", 0o755)
        for t in ("f16", "bf16", "q8_0", "q4_K", "q3_K"):   # mean (rms) and worst error against a double precision product, relative to the rms of the output
            for K, N, m in ((1280, 1280, 256), (3072, 3072, 256), (3840, 1024, 512)):
                z = {}
                for lib in D:
                    o = subprocess.run([str(D[lib] / "mmbench"), "16", "3", t, str(K), str(N), str(m)], cwd=D[lib], env=dict(env, LD_LIBRARY_PATH=str(D[lib]), GGML_CPU_TILED_OVER_REPACK="1"), capture_output=True, text=True).stdout
                    g = re.search(r"best ([0-9.]+) s.*max_abs (\S+) rms (\S+) rms_ref (\S+)", o); z[lib] = [float(x) for x in g.groups()] if g else o[-200:]
                q = [z["haswell"], z["zen4"]]; say(f"Z ERR {t} {K}x{N}x{m} rms AVX2 {q[0][2]/q[0][3]:.3e} AVX-512 {q[1][2]/q[1][3]:.3e} worst {q[0][1]/q[0][3]:.3e} {q[1][1]/q[1][3]:.3e} ms {q[0][0]*1e3:.2f} {q[1][0]*1e3:.2f}")
        def get(x):
            r, f = x.split(":"); p = M / f.replace("/", "_")
            if not p.exists(): urllib.request.urlretrieve(f"{HF}{r}/resolve/main/{f}", str(p) + ".part"); os.replace(str(p) + ".part", p)
            return str(p)
        for m, args in MODELS.items():
            args = [get(x) if ":" in x else x for x in args]
            for s, pr in PR.items():
                for lib in D:
                    o = O / f"{m}_{lib}_{s}.png"; t = time.time(); r = subprocess.run([str(D[lib] / "sd-cli"), *args, "--sampling-method", "euler", "-W", "512", "-H", "512", "-s", str(s), "--rng", "cpu", "--threads", "16", "-p", pr, "-o", str(o), "-v"], cwd=D[lib], env=dict(env, LD_LIBRARY_PATH=str(D[lib]), GGML_CPU_F16_PACKED="1", GGML_CPU_TILED_OVER_REPACK="1"), capture_output=True, text=True, errors="replace")
                    say(f"Z PIC {m} {s} {lib} rc {r.returncode} {time.time() - t:.1f} s {hashlib.sha256(o.read_bytes()).hexdigest()[:12] if o.exists() else (r.stdout + r.stderr)[-300:]}")
        v = W / "venv"
        if shutil.which("uv"): subprocess.run(["uv", "venv", "-q", str(v)], check=True); pip = ["uv", "pip", "install", "-q", "--python", str(v / "bin/python")]
        else: venv.create(v, with_pip=True); pip = [str(v / "bin/python"), "-m", "pip", "install", "-q"]
        subprocess.run(pip + ["torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cpu"], check=True); subprocess.run(pip + ["lpips", "pillow", "numpy"], check=True)
        (W / "score.py").write_text(SCORE); r = subprocess.run([str(v / "bin/python"), str(W / "score.py"), str(O)], env=dict(env, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1", TORCH_HOME=str(W / "th")), capture_output=True, text=True); [say(x) for x in r.stdout.splitlines() if x.startswith("Z ")]
        if r.returncode: rec["error"] = r.stderr[-1500:]
    except Exception: rec["error"] = traceback.format_exc()[-2000:]
    out.write_text(json.dumps(rec, indent=1)); return 0
sys.exit(main())
