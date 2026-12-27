#!/usr/bin/env python3
"""Z-Image (base) on Vulkan: which part of the engine makes the picture white. Released engines with switches, and one built here that writes the largest value of every tensor."""
import argparse, hashlib, json, os, re, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r34d"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--plan", default = "one"); p.add_argument("--lim", type = float, default = 60); p.add_argument("--rev", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "runs": []}; O = out.parent / "r34d"; O.mkdir(parents = True, exist_ok = True)
tmp = Path(os.environ.get("R34D_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r34d"; tmp.mkdir(parents = True, exist_ok = True); ENG = tmp / "eng"; ENG.mkdir(exist_ok = True)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
SDK = "1.4.328.1"; SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"
REL = "https://github.com/unslothai/stable-diffusion.cpp/releases/download/{0}/sd-{0}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"
def sh(c, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = ENG, env = {**env, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 2400)
    if q.returncode: r["build_log"] = q.stdout[-6000:]; save(); raise RuntimeError(f"rc {q.returncode}: {c[:120]} {q.stdout[-1500:]}")
built = {}
def build():
    t = time.time()
    try:
        S = ENG / "sdk/x86_64"
        sh(f"curl -fsSL --retry 5 --retry-all-errors -o s.tar.xz https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz & git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q {a.rev}; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; git apply {H}/measure.patch; cd ..; wait; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; python3 -m venv b; b/bin/pip install -q ninja cmake")
        sh("cd f; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DSD_VULKAN=ON; cmake --build build --target sd-cli; mkdir -p ../own; cp build/bin/sd-cli ../own/", PATH = f"{ENG}/b/bin:{S}/bin:" + env["PATH"], VULKAN_SDK = str(S)); built["ok"] = True
    except Exception as e: built["error"] = repr(e)[:1500]
    r["build"] = [round(time.time() - t), built]; save(); print("build", str(r["build"])[:300], flush = True)
def release(tag):
    d = ENG / tag
    if not d.exists(): sh(f"curl -fsSL --retry 5 --retry-all-errors -o {tag}.zip {REL.format(tag)}; python3 -m zipfile -e {tag}.zip {tag}")
    x = next(d.rglob("sd-cli")); x.chmod(0o755); return x
Z = "unsloth/Z-Image-GGUF"; T = "unsloth/Z-Image-Turbo-GGUF"
FILES = {"q4": (Z, "z-image-Q4_K_M.gguf"), "te": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), "vae": None, "turbo": (T, "z-image-turbo-Q4_K_M.gguf"), "q8": (Z, "z-image-Q8_0.gguf"), "bf16": (Z, "z-image-BF16.gguf")}
FILES["vae"] = ("unsloth/FLUX.1-schnell", "ae.safetensors")
def fetch(k):
    repo, f = FILES[k]; hit = lambda: next(iter(sorted((tmp / "hf/hub" / ("models--" + repo.replace("/", "--"))).glob(f"snapshots/*/{f}"))), None)
    for i in range(3):
        if hit(): return hit()
        t = time.time(); q = subprocess.run([sys.executable, str(H / "hubpin.py"), "fetch", repo, "--allow", f, "--limit-min", "25"], env = dict(env, HUBPIN_MIRROR = os.environ.get("HF_ENDPOINT", "")), capture_output = True, text = True); print("fetch", k, q.returncode, round(time.time() - t), (q.stdout + q.stderr)[-200:] if q.returncode else "", flush = True)
    if hit(): return hit()
    raise RuntimeError(f"no file {k}")
FOX = "A red fox sitting in fresh snow in front of a wooden cabin at dusk, warm light in the window, photo"
NEW, OLD, OLDER = "master-982-0518b34-ua1f8282", "master-982-0518b34-u1cffa3d", "master-982-0518b34-u0c69df2"
V = "GGML_VK_DISABLE_"
# name: (engine, model, extra switches, environment, size, steps)
ONE = [("rel_q4", NEW, "q4", "", {}), ("rel_turbo", NEW, "turbo", "", {}), ("rel_q4_nof16", NEW, "q4", "", {V + "F16": "1"}), ("rel_q4_nocoop", NEW, "q4", "", {V + "COOPMAT": "1"}), ("rel_q4_nofusion", NEW, "q4", "", {V + "FUSION": "1"}), ("rel_q4_nofa", NEW, "q4", "-fa", {}),
       ("rel_q4_tecpu", NEW, "q4", "--backend diffusion=Vulkan0,te=CPU,vae=Vulkan0", {}), ("rel_q4_vaecpu", NEW, "q4", "--backend diffusion=Vulkan0,te=Vulkan0,vae=CPU", {}), ("rel_q4_ditcpu", NEW, "q4", "--backend diffusion=CPU,te=Vulkan0,vae=Vulkan0", {}), ("old_q4", OLD, "q4", "", {}), ("older_q4", OLDER, "q4", "", {}),
       ("rel_q8", NEW, "q8", "", {}), ("own_q4", "own", "q4", "", {}), ("m_vk", "own", "q4", "", {"SD_MEASURE": "1"}, 256, 1), ("m_cpu", "own", "q4", "--backend diffusion=CPU,te=CPU,vae=CPU", {"SD_MEASURE": "1"}, 256, 1), ("m_turbo", "own", "turbo", "", {"SD_MEASURE": "1"}, 256, 1),
       *[(f"own_zp{b}", "own", "q4", "", {"SD_ZP": str(b)}) for b in (1, 2, 4, 8, 15)], ("m_vk15", "own", "q4", "", {"SD_MEASURE": "1", "SD_ZP": "15"}, 256, 1), ("rel_bf16", NEW, "bf16", "", {}), ("own_bf16_zp15", "own", "bf16", "", {"SD_ZP": "15"})]
PLAN = {"one": ONE}[a.plan]
def shot(name, eng, model, extra, e, px = 512, steps = 4):
    from PIL import Image
    x = {"name": name}; r["runs"].append(x); t = time.time()
    try:
        if eng == "own":
            B.join()
            if not built.get("ok"): raise RuntimeError("not built")
        cli = ENG / "own/sd-cli" if eng == "own" else release(eng); e = dict(e)
        if "SD_MEASURE" in e: e["SD_MEASURE"] = str(O / f"{name}.tsv")
        fa = [] if extra == "-fa" else ["--diffusion-fa"]; extra = "" if extra == "-fa" else extra
        if "--backend" not in extra: extra += " --backend diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0"
        cmd = [str(cli), "--diffusion-model", str(fetch(model)), "--vae", str(fetch("vae")), "--llm", str(fetch("te")), "-p", FOX, "-W", str(px), "-H", str(px), "--seed", "9", "--steps", str(steps), "--cfg-scale", "1", *fa, *extra.split(), "-o", str(O / f"{name}.png"), "-v"]
        t = time.time(); q = subprocess.run(cmd, env = {**env, **e, "LD_LIBRARY_PATH": str(cli.parent) + ":" + env.get("LD_LIBRARY_PATH", "")}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 900); (O / f"{name}.log").write_text(q.stdout[-60000:]); x["rc"] = q.returncode
        if (O / f"{name}.png").exists():
            import numpy as np
            g = np.asarray(Image.open(O / f"{name}.png").convert("RGB")).astype(float); x.update(mean = round(g.mean(), 1), std = round(g.std(), 1), white = bool(g.min() > 250), sha = hashlib.sha256(g.tobytes()).hexdigest()[:10])
        else: x["error"] = q.stdout[-600:]
    except Exception as ex: x["error"] = repr(ex)[:900]
    x["s"] = round(time.time() - t, 1); print(json.dumps(x)[:600], flush = True); save()
try:
    if a.state == "head":
        r["vk"] = next((l.strip() for l in subprocess.run(["bash", "-c", "vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo'"], capture_output = True, text = True).stdout.splitlines()), "")
        B = threading.Thread(target = build, daemon = True); B.start()
        for s in PLAN:
            if (time.time() - T0) / 60 > a.lim: r["cut"] = s[0]; break
            shot(*s)
except Exception as e: r["error"] = repr(e)[:900]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
