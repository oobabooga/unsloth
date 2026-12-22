#!/usr/bin/env python3
"""ggml Vulkan scalar flash attention on RDNA, with and without patch 0085 (one shared-library build, only libggml-vulkan differs).
A = base, B = head, K = head with GGML_VK_DISABLE_FA_RDNA_WAVE32=1. ops: test-backend-ops test + perf (FLASH_ATTN_EXT). e2e: Z-Image-Turbo Q4_K_M.
--nocm 1 turns cooperative matrices off, which sends an RDNA3 card down the RDNA2 path. Base state only."""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time, traceback
from pathlib import Path
ME = Path(__file__).resolve().parent
SHA, SDKV = "1cffa3d4", "1.4.328.1"; SDKSHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"
CLEAN = {k: v for k, v in os.environ.items() if not any(s in k.upper() for s in ("TOKEN", "SECRET", "PASSWORD"))}
HF = "https://huggingface.co/{}/resolve/main/{}"
FILES = [("unsloth/Z-Image-Turbo-GGUF", "z-image-turbo-Q4_K_M.gguf"), ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), ("unsloth/FLUX.1-schnell", "ae.safetensors")]


def main():
    p = argparse.ArgumentParser()
    for x in ("--state", "--checkout", "--out"): p.add_argument(x, required=True)
    p.add_argument("--nocm", default="0"); p.add_argument("--work", default=""); p.add_argument("--lock", default=""); p.add_argument("--px", default="1024"); p.add_argument("--steps", default="8")
    a, _ = p.parse_known_args(); out = Path(a.out).resolve(); rec = {"state": a.state, "nocm": a.nocm}
    def save(): out.write_text(json.dumps(rec, indent=1, default=str))
    save()
    if a.state != "base": rec["note"] = "all work is in the base state"; save(); return 0
    W = Path(a.work or Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "rdna2"); W.mkdir(parents=True, exist_ok=True); art = out.parent / "rdna2"; art.mkdir(exist_ok=True)
    env = dict(CLEAN); lock = a.lock.split() if a.lock else []
    try:
        def sh(c, name):
            t = time.time(); r = subprocess.run(["bash", "-c", "set -o pipefail; " + c], cwd=W, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            (art / f"{name}.log").write_text(r.stdout[-60000:]); rec[f"t_{name}"] = round(time.time() - t, 1); save()
            if r.returncode: raise RuntimeError(f"{name}: " + r.stdout[-1800:])
            return r.stdout
        rec["nproc"] = len(os.sched_getaffinity(0)); j = min(16, rec["nproc"])
        if not (W / "venv/bin/ninja").exists():
            sh("(command -v uv >/dev/null && uv venv -q venv && uv pip install -q --python venv/bin/python 'cmake<4' ninja numpy pillow) || (python3 -m venv venv && venv/bin/pip install -q 'cmake<4' ninja numpy pillow)", "venv")
        env["PATH"] = f"{W/'venv/bin'}:" + env["PATH"]
        if not (W / "sdk/x86_64/bin/glslc").exists():
            u = f"https://sdk.lunarg.com/sdk/download/{SDKV}/linux/vulkansdk-linux-x86_64-{SDKV}.tar.xz"
            sh(f"curl -fsSL --retry 3 -o sdk.tar.xz {u} && echo '{SDKSHA}  sdk.tar.xz' | sha256sum -c && mkdir -p sdk && python3 -c \"import tarfile; tarfile.open('sdk.tar.xz').extractall('sdk')\" && mv sdk/{SDKV}/* sdk/ && rm sdk.tar.xz", "sdk")
        S = W / "sdk/x86_64"; env["VULKAN_SDK"] = str(S); env["PATH"] = f"{S/'bin'}:" + env["PATH"]
        if not (W / "fk").exists():
            sh(f"git clone -q https://github.com/unslothai/stable-diffusion.cpp fk && cd fk && git checkout -q {SHA} && git submodule update --init --recursive ggml && git submodule update --init --depth 1 thirdparty/cutlass"
               " && for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done", "src")
        sh("cmake -S fk -B b -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_VULKAN=ON -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=ON -DGGML_BUILD_TESTS=ON"
           f" -DSD_BUILD_SHARED_LIBS=ON -DSD_BUILD_SHARED_GGML_LIB=ON -DBUILD_SHARED_LIBS=ON -DVulkan_INCLUDE_DIR={S}/include -DVulkan_LIBRARY={S}/lib/libvulkan.so -DVulkan_GLSLC_EXECUTABLE={S}/bin/glslc"
           f" && cmake --build b -j {j} --target sd-cli test-backend-ops", "build_base")
        for n in "A": shutil.rmtree(W / n, ignore_errors=True); shutil.copytree(W / "b/bin", W / n, symlinks=True)
        sh(f"git -C fk/ggml apply {ME.parent}/patches/0085-ggml-vulkan-rdna-scalar-fa-wave32.patch; cmake --build b -j {j} --target sd-cli test-backend-ops", "build_head")
        shutil.rmtree(W / "B", ignore_errors=True); shutil.copytree(W / "b/bin", W / "B", symlinks=True)

        def E(k):
            e = dict(env, LD_LIBRARY_PATH=str(W / ("A" if k == "A" else "B")))
            if a.nocm == "1": e.update(GGML_VK_DISABLE_COOPMAT="1", GGML_VK_DISABLE_COOPMAT2="1")
            if k == "K": e["GGML_VK_DISABLE_FA_RDNA_WAVE32"] = "1"
            return e

        def run(k, exe, args, name, to=3000):
            d = W / ("A" if k == "A" else "B"); t = time.time()
            r = subprocess.run([*lock, str(d / exe), *args], env=E(k), capture_output=True, text=True, timeout=to, cwd=d); x = r.stdout + r.stderr
            (art / f"{name}.log").write_text(x[-200000:]); return r.returncode, x, round(time.time() - t, 2)
        for k in "AB":
            rc, x, w = run(k, "test-backend-ops", ["test", "-o", "FLASH_ATTN_EXT", "-b", "Vulkan0"], f"test_{k}")
            cl = re.sub(r"\x1b\[[0-9;]*m", "", x); rec[f"test_{k}"] = {"rc": rc, "s": w, "ok": len(re.findall(r": OK", cl)), "fail": [y[:300] for y in cl.splitlines() if "FAIL" in y][:12], "sum": re.findall(r"\d+/\d+ tests passed", cl),
                                                                      "dev": [y[:240] for y in cl.splitlines() if "ggml_vulkan: 0" in y][:1]}; save()
        rec["perf"] = []
        for i, k in enumerate("ABBAK"):
            rc, x, w = run(k, "test-backend-ops", ["perf", "-o", "FLASH_ATTN_EXT", "-b", "Vulkan0"], f"perf_{i}{k}")
            cl = re.sub(r"\x1b\[[0-9;]*m", "", x); rec["perf"].append({"arm": k, "rc": rc, "rows": [re.sub(r"\s+", " ", y)[:330] for y in cl.splitlines() if "FLASH_ATTN_EXT(" in y]}); save()
        f = []
        for r, n in FILES:
            t = W / "m" / n
            if not t.exists(): t.parent.mkdir(exist_ok=True); sh(f"curl -fsSL --retry 5 -o {t}.part {HF.format(r, n)} && mv {t}.part {t}", "dl_" + n[:8])
            f.append(str(t))
        rec["e2e"] = []
        for i, k in enumerate("ABBAABBAK"):
            o = art / f"z_{i}{k}.png"
            rc, x, w = run(k, "sd-cli", ["--diffusion-model", f[0], "--llm", f[1], "--vae", f[2], "--cfg-scale", "1", "--steps", a.steps, "-W", a.px, "-H", a.px, "-s", "42", "--rng", "cpu", "--flash-attn", "off,diffusion=on,te=auto",
                                         "--conv-direct", "off,vae=auto", "-p", "a red fox walking through fresh snow at sunrise, soft golden light, detailed fur, cinematic", "-o", str(o), "-v"], f"e2e_{i}{k}")
            g = lambda q: (lambda m: float(m[1]) if m else None)(re.search(q, x))
            rec["e2e"].append({"arm": k, "rc": rc, "wall_s": w, "sampling": g(r"\] sampling completed, taking ([0-9.]+)"), "te": g(r"get_learned_condition completed, taking ([0-9.]+)"), "vae": g(r"decode_first_stage completed, taking ([0-9.]+)"),
                               "png": hashlib.sha256(o.read_bytes()).hexdigest()[:16] if o.exists() else x[-700:]}); save()
        q = sh(f"venv/bin/python - <<'P'\nimport numpy as np,json\nfrom PIL import Image\nL=lambda n:np.asarray(Image.open('{art}/'+n).convert('RGB')).astype(float)\nz=L('z_0A.png')\nR={{}}\nfor n in ('z_1B.png','z_3A.png','z_8K.png'):\n  d=L(n)-z; m=(d**2).mean(); R[n]=dict(psnr=None if m==0 else round(10*np.log10(65025/m),2),maxabs=float(abs(d).max()))\nprint(json.dumps(R))\nP", "psnr")
        rec["psnr_vs_A0"] = json.loads(q.strip().splitlines()[-1])
        for o in art.glob("z_*.png"):
            if o.name[2] not in "018": o.unlink()
    except Exception: rec["error"] = traceback.format_exc()[-2600:]
    save(); print(json.dumps(rec, default=str)[:7000]); return 0


if __name__ == "__main__": sys.exit(main())
