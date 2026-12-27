#!/usr/bin/env python3
"""Z-Image (base) on Vulkan: which part of the engine makes the picture white. Released engines with switches, and one built here that writes the largest value of every tensor."""
import argparse, hashlib, json, os, re, subprocess, sys, threading, time
from pathlib import Path
H = Path(__file__).resolve().parent / "r34k"; sys.path.insert(0, str(H))
p = argparse.ArgumentParser(); p.add_argument("--state", required = True); p.add_argument("--checkout"); p.add_argument("--out", required = True); p.add_argument("--plan", default = "one"); p.add_argument("--lim", type = float, default = 60); p.add_argument("--rev", default = "")
a, _ = p.parse_known_args(); out = Path(a.out).resolve(); T0 = time.time(); r = {"state": a.state, "runs": []}; O = out.parent / "r34k"; O.mkdir(parents = True, exist_ok = True)
tmp = Path(os.environ.get("R34K_TMP") or os.environ.get("RUNNER_TEMP") or "/tmp") / "r34k"; tmp.mkdir(parents = True, exist_ok = True); ENG = tmp / "eng"; ENG.mkdir(exist_ok = True)
env = {k: v for k, v in os.environ.items() if "TOKEN" not in k and "API_KEY" not in k}
env.update(HF_HOME = str(tmp / "hf"), HF_HUB_CACHE = str(tmp / "hf/hub"), HF_XET_CACHE = str(tmp / "hf/xet"), HF_ASSETS_CACHE = str(tmp / "hf/assets"), HF_HUB_DISABLE_IMPLICIT_TOKEN = "1", HF_HUB_DISABLE_PROGRESS_BARS = "1")
save = lambda: out.write_text(json.dumps(r, indent = 1), encoding = "utf-8")
SDK = "1.4.328.1"; SHA = "241e75b56c91c0d210ed07a7c638ec05a3e5b0e4c66ba9f0ba0f102d823ad6bf"
REL = "https://github.com/unslothai/stable-diffusion.cpp/releases/download/{0}/sd-{0}-bin-Linux-Ubuntu-22.04-x86_64-vulkan.zip"
def sh(c, **e):
    q = subprocess.run(["bash", "-c", "set -euo pipefail; " + c], cwd = ENG, env = {**env, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 2400)
    if q.returncode: r["build_log"] = q.stdout[-6000:]; save(); raise RuntimeError(f"rc {q.returncode}: {c[:120]} {q.stdout[-1500:]}")
built = {}
def test(n, how, e):
    try: sh(how.format(n), **e)
    except Exception as x: r["tests"][n] = repr(x)[:1800]; return
    for tag, sw in (("", {}), ("_nocoop", {V + "COOPMAT": "1"})):
        q = subprocess.run([str(ENG / f"test{n}")], env = {**env, **sw}, capture_output = True, text = True, timeout = 900); r["tests"][n + tag] = [q.returncode, [l for l in q.stdout.splitlines() if "RESULT" in l or "device" in l][-40:], q.stderr[-300:]]
    save()
def build():
    t = time.time()
    try:
        S = ENG / "sdk/x86_64"
        sh(f"curl -fsSL --retry 5 --retry-all-errors -o s.tar.xz https://sdk.lunarg.com/sdk/download/{SDK}/linux/vulkansdk-linux-x86_64-{SDK}.tar.xz & git clone -q https://github.com/unslothai/stable-diffusion.cpp f; cd f; git checkout -q {a.rev}; git submodule update -q --init --depth 1 ggml; for p in scripts/unsloth/ggml-patches/*.patch; do git -C ggml apply ../$p; done; git apply {H}/measure.patch; cd ..; wait; echo '{SHA}  s.tar.xz' | sha256sum --check --strict; mkdir sdk; tar -xJf s.tar.xz -C sdk --strip-components=1; python3 -m venv b; b/bin/pip install -q ninja cmake")
        e = dict(PATH = f"{ENG}/b/bin:{S}/bin:" + env["PATH"], VULKAN_SDK = str(S)); r["tests"] = {}
        TEST = "cd f; g++ -std=c++17 -O2 -DGGML_MAX_NAME=160 -I. -Iinclude -Isrc -Iggml/include -Iggml/src -Ithirdparty scripts/unsloth/test-zimage-large-values.cpp -o ../test{0} -Wl,--start-group $(find build -name '*.a') -Wl,--end-group $(ls ../sdk/x86_64/lib/libvulkan.so* /usr/lib/x86_64-linux-gnu/libvulkan.so* 2>/dev/null | head -1) -fopenmp -lpthread -ldl"
        sh(f"cd f; git apply {H}/test.patch; cmake -G Ninja -B build -DCMAKE_BUILD_TYPE=Release -DSD_BUILD_EXAMPLES=ON -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_WEBP=OFF -DSD_WEBM=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DSD_VULKAN=ON; cmake --build build --target sd-cli; mkdir -p ../own0 ../own1; cp build/bin/sd-cli ../own0/", **e); test("0", TEST, e)
        sh(f"cd f; git apply {H}/{'lokr' if a.plan == 'lokr' else 'cpu'}.patch; cmake --build build --target sd-cli; cp build/bin/sd-cli ../own1/", **e); built["ok"] = True; test("1", TEST, e)
    except Exception as e: built["error"] = repr(e)[:1500]
    r["build"] = [round(time.time() - t), built]; save(); print("build", str(r["build"])[:300], flush = True)
def release(tag):
    d = ENG / tag
    if not d.exists(): sh(f"curl -fsSL --retry 5 --retry-all-errors -o {tag}.zip {REL.format(tag)}; python3 -m zipfile -e {tag}.zip {tag}")
    x = next(d.rglob("sd-cli")); x.chmod(0o755); return x
Z = "unsloth/Z-Image-GGUF"; T = "unsloth/Z-Image-Turbo-GGUF"
FILES = {"q4": (Z, "z-image-Q4_K_M.gguf"), "te": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf"), "vae": None, "turbo": (T, "z-image-turbo-Q4_K_M.gguf"), "q8": (Z, "z-image-Q8_0.gguf"), "bf16": (Z, "z-image-BF16.gguf"), "f16": (Z, "z-image-F16.gguf"), "q40": (Z, "z-image-Q4_0.gguf"), "q5m": (Z, "z-image-Q5_K_M.gguf"), "q50": (Z, "z-image-Q5_0.gguf"), "q3m": (Z, "z-image-Q3_K_M.gguf")}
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
LONG = "--cfg-scale 4"; CPUD = "--backend diffusion=CPU,te=Vulkan0,vae=Vulkan0"; CPU3 = "--backend diffusion=CPU,te=Vulkan0,vae=Vulkan0"
TWO = [("fix_q4", "own1", "q4", "", {}), ("fix_q4_20", "own1", "q4", LONG, {}, 512, 20), ("cpu_q4_20", NEW, "q4", LONG + " " + CPUD, {}, 512, 20), ("fix_q4_20_nocoop", "own1", "q4", LONG, {V + "COOPMAT": "1"}, 512, 20), ("m_fix_20", "own1", "q4", LONG, {"SD_MEASURE": "1"}, 512, 20), ("m_fix_mug", "own1", "q4", "MUG " + LONG, {"SD_MEASURE": "1"}, 512, 20),
       ("cpu0", "own0", "q4", CPU3, {}, 256, 2), ("cpu1", "own1", "q4", CPU3, {}, 256, 2), ("own_q40", "own0", "q40", "", {}), ("fix_q40", "own1", "q40", "", {}), ("fix_q40_20", "own1", "q40", LONG, {}, 512, 20), ("own_q5m", "own0", "q5m", "", {}), ("fix_q5m", "own1", "q5m", "", {}), ("own_f16", "own0", "f16", "", {}), ("fix_f16", "own1", "f16", "", {}), ("fix_f16_nocoop", "own1", "f16", "", {V + "COOPMAT": "1"}),
       ("own_bf16", "own0", "bf16", "", {}), ("fix_bf16", "own1", "bf16", "", {}), ("turbo0_nocoop", "own0", "turbo", "", {V + "COOPMAT": "1"}, 512, 8), ("turbo1_nocoop", "own1", "turbo", "", {V + "COOPMAT": "1"}, 512, 8),
       *[(f"t{i}_{m}_{'main' if e == 'own0' else 'fix'}", e, m, "", {}, 1024, 8) for i in range(4) for m in ("turbo", "q4", "q8") for e in (("own0", "own1") if i % 2 else ("own1", "own0"))]]
NC = {V + "COOPMAT": "1"}; ALLCPU = "--backend diffusion=CPU,te=Vulkan0,vae=Vulkan0"
THREE = [("fix_q4_20", "own1", "q4", LONG, {}, 512, 20), ("fix_q40", "own1", "q40", "", {}), ("cpu_q40", "own0", "q40", ALLCPU, {}), *[(f"q40_w{w}_q{q}", "own1", "q40", "", {"SD_ZW": str(w), "SD_ZQ": str(q)}) for w, q in ((128, 16), (1024, 64), (4096, 16), (4096, 256), (16384, 256))], ("m_q40", "own1", "q40", "", {"SD_MEASURE": "1"}, 512, 2), ("m_q40_big", "own1", "q40", "", {"SD_MEASURE": "1", "SD_ZW": "16384", "SD_ZQ": "256"}, 512, 2),
       ("fix_q4_20_nocoop", "own1", "q4", LONG, NC, 512, 20), ("own_q50", "own0", "q50", "", {}), ("fix_q50", "own1", "q50", "", {}), ("own_q3m", "own0", "q3m", "", {}), ("fix_q3m", "own1", "q3m", "", {}), ("cpu_q3m", "own0", "q3m", ALLCPU, {}),
       ("cpu_turbo", "own0", "turbo", ALLCPU, {}, 512, 8), ("main_turbo", "own0", "turbo", "", {}, 512, 8), ("fix_turbo", "own1", "turbo", "", {}, 512, 8), ("cpu_turbo_mug", "own0", "turbo", "MUG " + ALLCPU, {}, 512, 8), ("main_turbo_mug", "own0", "turbo", "MUG", {}, 512, 8), ("fix_turbo_mug", "own1", "turbo", "MUG", {}, 512, 8), *[(f"turbo_w{w}", "own1", "turbo", "", {"SD_ZW": str(w)}, 512, 8) for w in (128, 256, 512)], ("turbo1_nocoop", "own1", "turbo", "", NC, 512, 8),
       ("cpu0", "own0", "q4", ALLCPU, {}, 256, 2), ("cpu1", "own1", "q4", ALLCPU, {}, 256, 2), ("fix_f16", "own1", "f16", "", {}), ("own_bf16", "own0", "bf16", "", {}), ("fix_bf16", "own1", "bf16", "", {}),
       *[(f"t{i}_{m}_{'main' if e == 'own0' else 'fix'}", e, m, "", {}, 1024, 8) for i in range(3) for m in ("turbo", "q8") for e in (("own0", "own1") if i % 2 else ("own1", "own0"))], ("fix_q4_1024", "own1", "q4", LONG, {}, 1024, 20)]
PAIR = lambda i: ("own0", "own1") if i % 2 else ("own1", "own0"); W = lambda e: "main" if e == "own0" else "fix"
FOUR = [("warm", "own1", "turbo", "", {}, 512, 4), ("fix_q4_20", "own1", "q4", LONG, {}, 512, 20), ("fix_q4_20_nocoop", "own1", "q4", LONG, NC, 512, 20), ("fix_mug_20", "own1", "q4", "MUG " + LONG, {}, 512, 20), ("cpu_mug_20", "own0", "q4", "MUG " + LONG + " " + CPUD, {}, 512, 20), ("fix_q4_1024", "own1", "q4", LONG, {}, 1024, 20), ("m_fix_1024", "own1", "q4", "", {"SD_MEASURE": "1"}, 1024, 4), ("fix_q40", "own1", "q40", "", {}), ("fix_q50", "own1", "q50", "", {}), ("fix_q3m", "own1", "q3m", "", {}),
        ("cpu_turbo", "own0", "turbo", ALLCPU, {}, 512, 8), ("main_turbo", "own0", "turbo", "", {}, 512, 8), ("fix_turbo", "own1", "turbo", "", {}, 512, 8), ("cpu_turbo_mug", "own0", "turbo", "MUG " + ALLCPU, {}, 512, 8), ("main_turbo_mug", "own0", "turbo", "MUG", {}, 512, 8), ("fix_turbo_mug", "own1", "turbo", "MUG", {}, 512, 8), ("fix_turbo_qonly", "own1", "turbo", "", {"SD_ZW": "128"}, 512, 8), ("main_turbo_nocoop", "own0", "turbo", "", NC, 512, 8), ("fix_turbo_nocoop", "own1", "turbo", "", NC, 512, 8),
        ("cpu0", "own0", "q4", ALLCPU, {}, 256, 2), ("cpu1", "own1", "q4", ALLCPU, {}, 256, 2), ("own_f16", "own0", "f16", "", {}), ("fix_f16", "own1", "f16", "", {}), ("own_bf16", "own0", "bf16", "", {}), ("fix_bf16", "own1", "bf16", "", {}),
        *[(f"t{i}{x}_turbo_{W(e)}", e, "turbo", "", {}, 1024, 8) for i in range(5) for x, e in zip("abcd", (*PAIR(i), *PAIR(i + 1)))], *[(f"n{i}_turbo_{W(e)}", e, "turbo", "", NC, 512, 8) for i in range(4) for e in PAIR(i)]]
FIVE = [("warm", "own1", "turbo", "", {}, 512, 4), ("fix_q4_20", "own1", "q4", LONG, {}, 512, 20), ("fix_q40", "own1", "q40", "", {}), ("fix_q3m", "own1", "q3m", "", {}), ("main_turbo", "own0", "turbo", "", {}, 512, 8), ("fix_turbo", "own1", "turbo", "", {}, 512, 8), ("main_turbo_mug", "own0", "turbo", "MUG", {}, 512, 8), ("fix_turbo_mug", "own1", "turbo", "MUG", {}, 512, 8),
        *[(f"t{i}{x}_turbo_{W(e)}", e, "turbo", "", {}, 1024, 8) for i in range(3) for x, e in zip("abcd", (*PAIR(i), *PAIR(i + 1)))], ("fix_q40_20", "own1", "q40", LONG, {}, 512, 20), ("fix_mug_20", "own1", "q4", "MUG " + LONG, {}, 512, 20), ("fix_q4_20_nocoop", "own1", "q4", LONG, NC, 512, 20), ("fix_q40_nocoop", "own1", "q40", "", NC), ("fix_f16", "own1", "f16", "", {}), ("fix_q4_1024", "own1", "q4", LONG, {}, 1024, 20)]
SIX = [("own_f16", "own0", "f16", "", {}), ("fix_f16", "own1", "f16", "", {}), ("m_own_f16", "own0", "f16", "", {"SD_MEASURE": "1"}), ("m_fix_f16", "own1", "f16", "", {"SD_MEASURE": "1"}), ("fix_f16_nofusion", "own1", "f16", "", {V + "FUSION": "1"}), ("fix_f16_nocoop", "own1", "f16", "", NC), ("fix_f16_1", "own1", "f16", "", {}, 512, 1), ("own_f16_1", "own0", "f16", "", {}, 512, 1),
       ("fix_f16_w128", "own1", "f16", "", {"SD_ZW": "128"}), ("fix_f16_q1", "own1", "f16", "", {"SD_ZQ": "1"}), ("own_f16_20", "own0", "f16", LONG, {}, 512, 20), ("m_fix_q4", "own1", "q4", "", {"SD_MEASURE": "1"}), ("fix_q4_1536", "own1", "q4", LONG, {}, 1536, 20), ("m_fix_q4_1536", "own1", "q4", "", {"SD_MEASURE": "1"}, 1536, 2)]
C = "--backend diffusion=CPU,te=Vulkan0,vae=Vulkan0"; ME = {"SD_MEASURE": "1"}
for k in ("q40", "q41", "q51"): FILES[k] = (Z, f"z-image-{k[0].upper()}{k[1]}_{k[2]}.gguf"); FILES["t" + k] = (T, f"z-image-turbo-{k[0].upper()}{k[1]}_{k[2]}.gguf")
FILES["turbobf"] = (T, "z-image-turbo-BF16.gguf")
A = [("m_main_q40", "own0", "q40", C, ME, 512, 2), ("m_fix_q40", "own1", "q40", C, ME, 512, 4), ("m_fix_q41", "own1", "q41", C, ME, 512, 4), ("m_fix_q51", "own1", "q51", C, ME, 512, 4), ("main_q41", "own0", "q41", C, {}, 512, 4), ("main_q51", "own0", "q51", C, {}, 512, 4),
     ("bf16", "own0", "bf16", "", {}, 512, 4), ("fix_q40_20", "own1", "q40", LONG + " " + C, {}, 512, 20), ("fix_q40_mug_20", "own1", "q40", "MUG " + LONG + " " + C, {}, 512, 20), ("m_turbo_q40", "own0", "tq40", C, ME, 512, 2),
     *[(f"t{i}_turbo_{W(e)}", e, "tq40", C, {}, 512, 8) for i in range(2) for e in PAIR(i)], ("turbo_bf16", "own0", "turbobf", "", {}, 512, 8), ("cpu0", "own0", "q4", C, {}, 256, 2), ("cpu1", "own1", "q4", C, {}, 256, 2), ("vk0", "own0", "q40", "", {}, 512, 4), ("vk1", "own1", "q40", "", {}, 512, 4)]
# Survey: the largest input of every layer in the other families. name: (files by option, steps, guidance, options)
Q34 = ("unsloth/Qwen3-VL-4B-Instruct-GGUF", "Qwen3-VL-4B-Instruct-Q8_0.gguf"); Q38 = ("unsloth/Qwen3-VL-8B-Instruct-GGUF", "Qwen3-VL-8B-Instruct-UD-Q4_K_XL.gguf"); F2 = ("unsloth/FLUX.2-klein-4B", "vae/diffusion_pytorch_model.safetensors"); F3 = ("unsloth/flux-3-image-klein-FP8", "vae/diffusion_pytorch_model.safetensors"); QV = ("unsloth/Qwen-Image-2.1-FP8", "vae/qwen_image_2.1_vae_bf16.safetensors"); KV = ("unsloth/Krea-2-Turbo", "vae/diffusion_pytorch_model.safetensors")
FAM = {"flux3_base": ({"diffusion-model": ("unsloth/flux-3-image-klein-base-GGUF", "flux-3-image-klein-base-Q4_K_M.gguf"), "vae": F3, "llm": Q34}, 20, 4, ""), "flux3": ({"diffusion-model": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-Q4_K_M.gguf"), "vae": F3, "llm": Q34}, 8, 1, ""),
       "qwen21": ({"diffusion-model": ("unsloth/Qwen-Image-2.1-GGUF", "qwen-image-2.1-Q4_K_M.gguf"), "vae": QV, "llm": Q38}, 20, 4, ""), "qwen21_turbo": ({"diffusion-model": ("unsloth/Qwen-Image-2.1-Turbo-GGUF", "qwen-image-2.1-turbo-Q4_K_M.gguf"), "vae": QV, "llm": Q38}, 8, 1, ""),
       "krea2_raw": ({"diffusion-model": ("vantagewithai/Krea-2-Raw-GGUF", "krea2_raw-Q4_K_M.gguf"), "vae": KV, "llm": Q34}, 20, 4, ""), "krea2_turbo": ({"diffusion-model": ("vantagewithai/Krea-2-Turbo-GGUF", "krea2_turbo-Q4_K_M.gguf"), "vae": KV, "llm": Q34}, 8, 1, ""),
       "flux2_4b": ({"diffusion-model": ("unsloth/FLUX.2-klein-4B-GGUF", "flux-2-klein-4b-Q4_K_M.gguf"), "vae": F2, "llm": ("unsloth/Qwen3-4B-GGUF", "Qwen3-4B-BF16.gguf")}, 4, 1, "--vae-format flux2"),
       "wan5": ({"diffusion-model": ("unsloth/Wan2.2-TI2V-5B-GGUF", "Wan2.2-TI2V-5B-Q4_K_M.gguf"), "vae": ("unsloth/Wan2.2-TI2V-5B-GGUF", "VAE/Wan2.2_VAE.safetensors"), "t5xxl": ("city96/umt5-xxl-encoder-gguf", "umt5-xxl-encoder-Q4_K_M.gguf")}, 20, 5, "-M vid_gen --video-frames 17 --flow-shift 5"),
       "qwen_edit": ({"diffusion-model": ("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q4_K_M.gguf"), "vae": ("Qwen/Qwen-Image", "vae/diffusion_pytorch_model.safetensors"), "qwen2vl": ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf")}, 12, 4, "--flow-shift 3"),
       "h3_image": ({"diffusion-model": ("unsloth/MiniMax-H3-Image-GGUF", "minimax_h3_image_pruned-Q4_K_M.gguf"), "vae": ("MiniMaxAI/MiniMax-H3-Image", "vae/diffusion_pytorch_model.safetensors"), "llm": ("unsloth/MiniMax-H3-GGUF", "qwen3vl_32b_minimax_h3-Q4_K_M.gguf")}, 12, 4, ""),
       "ltx25_dev": ({"diffusion-model": ("unsloth/LTX-2.5-GGUF", "ltx-2.5-22b-dev-Q4_K_M.gguf"), "vae": ("unsloth/LTX-2.5-GGUF", "vae/ltx-2.5-video-vae-conv-bf16.safetensors"), "audio-vae": ("unsloth/LTX-2.5-GGUF", "vae/ltx-2.5-audio-vae-bf16.safetensors"), "llm": ("unsloth/LTX-2.5-GGUF", "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors")}, 12, 4, "-M vid_gen --video-frames 25 --fps 24")}
SURVEY = [(f"{n}{t}", n, m) for n in ("qwen21", "flux3_base", "krea2_raw", "krea2_turbo", "qwen21_turbo", "flux3", "flux2_4b", "wan5", "qwen_edit", "h3_image", "ltx25_dev") for t, m in (("_m", True),)]
for n, (f, *_ ) in FAM.items(): FILES.update({f"{n}:{k}": v for k, v in f.items()})
BB = [("m_vk_q41", "own1", "q41", LONG, ME, 512, 20), ("m_vk_q51", "own1", "q51", "", ME, 512, 4), ("m_vk_q40", "own1", "q40", LONG, ME, 512, 20), ("m_vk_tq41", "own1", "tq41", "", ME, 512, 8), ("fix_q41", "own1", "q41", C, {}, 512, 4), ("fix_q51", "own1", "q51", C, {}, 512, 4), ("fix_q40", "own1", "q40", C, {}, 512, 4), ("bf16", "own0", "bf16", "", {}, 512, 4),
      ("fix_q41_20", "own1", "q41", LONG + " " + C, {}, 512, 20), ("fix_q51_20", "own1", "q51", LONG + " " + C, {}, 512, 20), ("main_tq41", "own0", "tq41", C, {}, 512, 8), ("fix_tq41", "own1", "tq41", C, {}, 512, 8), ("vk_tq41", "own0", "tq41", "", {}, 512, 8), ("vk1_tq41", "own1", "tq41", "", {}, 512, 8)]
CC = [("main_q40", "own0", "q40", C, {}, 512, 4), ("fix_q40", "own1", "q40", C, {}, 512, 4), ("fix_q41", "own1", "q41", C, {}, 512, 4), ("fix_q51", "own1", "q51", C, {}, 512, 4), ("fix_q40_20", "own1", "q40", LONG + " " + C, {}, 512, 20), ("fix_q41_mug_20", "own1", "q41", "MUG " + LONG + " " + C, {}, 512, 20), *[(f"t{i}_turbo_{W(e)}", e, "tq40", C, {}, 512, 8) for i in range(2) for e in PAIR(i)],
      ("turbo_mug_main", "own0", "tq40", "MUG " + C, {}, 512, 8), ("turbo_mug_fix", "own1", "tq40", "MUG " + C, {}, 512, 8), ("turbo_bf16", "own0", "turbobf", "", {}, 512, 8), ("bf16", "own0", "bf16", "", {}, 512, 4), ("cpu0", "own0", "q4", C, {}, 256, 2), ("cpu1", "own1", "q4", C, {}, 256, 2), ("vk0", "own0", "q40", "", {}, 512, 4), ("vk1", "own1", "q40", "", {}, 512, 4), ("fix_q51_1024", "own1", "q51", LONG + " " + C, {}, 1024, 8)]
def survey(name, fam, measure):
    x = {"name": name}; r["runs"].append(x); f, steps, cfg, extra = FAM[fam]; t = time.time()
    try:
        B.join()
        if not built.get("ok"): raise RuntimeError("not built")
        got = {k: fetch(f"{fam}:{k}") for k in f}; x["fetch_s"] = round(time.time() - t); ext = ".avi" if "vid_gen" in extra else ".png"; o = O / f"{name}{ext}"
        cmd = [str(ENG / "own1/sd-cli"), *[v for k, q in got.items() for v in (f"--{k}", str(q))], "-p", FOX, "-W", "512", "-H", "512" if ext == ".png" else "320", "--seed", "9", "--steps", str(steps), "--cfg-scale", str(cfg), "--diffusion-fa", "--backend", "diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0", *extra.split(), "-o", str(o), "-v"]
        q = subprocess.run(cmd, env = {**env, **({"SD_MEASURE": str(O / f"{name}.tsv")} if measure else {})}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 1500); (O / f"{name}.log").write_text(q.stdout[-60000:]); x["rc"] = q.returncode
        if not o.exists(): x["error"] = q.stdout[-900:]
        elif ext == ".png":
            import numpy as np
            from PIL import Image
            g = np.asarray(Image.open(o).convert("RGB")).astype(float); x.update(mean = round(g.mean(), 1), std = round(g.std(), 1), white = bool(g.min() > 250))
        else: x.update(mean = -1, bytes = o.stat().st_size)
        for q in got.values():
            if any(n in str(q) for n in ("Qwen3-VL-4B", "Qwen3-VL-8B", "Qwen3-4B")) or "vae" in str(q): continue
            Path(q).resolve().unlink(missing_ok = True); Path(q).unlink(missing_ok = True)
    except Exception as ex: x["error"] = repr(ex)[:900]
    x["s"] = round(time.time() - t, 1); print(json.dumps(x)[:700], flush = True); save()
MUG = "A blue ceramic mug on a wooden table next to a small sign that says OPEN, morning light, photo"
def shot(name, eng, model, extra, e, px = 512, steps = 4):
    from PIL import Image
    ask = MUG if extra.startswith("MUG") else FOX; extra = extra.removeprefix("MUG")
    lora = re.search(r"LORA:(\S+)", extra); extra = re.sub(r"LORA:\S+", "", extra)
    x = {"name": name}; r["runs"].append(x); t = time.time()
    try:
        if eng.startswith("own"):
            B.join()
            if not built.get("ok"): raise RuntimeError("not built")
        cli = ENG / eng / "sd-cli" if eng.startswith("own") else release(eng); e = dict(e)
        if "SD_MEASURE" in e: e["SD_MEASURE"] = str(O / f"{name}.tsv")
        fa = [] if extra == "-fa" else ["--diffusion-fa"]; extra = "" if extra == "-fa" else extra
        if "--backend" not in extra: extra += " --backend diffusion=Vulkan0,te=Vulkan0,vae=Vulkan0"
        if lora:
            if not LD.exists(): adapters()
            ask += f" <lora:{lora[1]}>"; extra += f" --lora-model-dir {LD}"
        cmd = [str(cli), "--diffusion-model", str(fetch(model)), "--vae", str(fetch("vae")), "--llm", str(fetch("te")), "-p", ask, "-W", str(px), "-H", str(px), "--seed", "9", "--steps", str(steps), *(["--cfg-scale", "1"] if "--cfg-scale" not in extra else []), *fa, *extra.split(), "-o", str(O / f"{name}.png"), "-v"]
        t = time.time(); q = subprocess.run(cmd, env = {**env, **e, "LD_LIBRARY_PATH": str(cli.parent) + ":" + env.get("LD_LIBRARY_PATH", "")}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 1500); (O / f"{name}.log").write_text(q.stdout[-60000:]); x["rc"] = q.returncode; x["sample_s"] = [float(v) for v in re.findall(r"sampling completed, taking ([0-9.]+)s", q.stdout)]; x["step"] = re.findall(r"([0-9.]+(?:s/it|it/s))", q.stdout)[-1:]
        if (O / f"{name}.png").exists():
            import numpy as np
            g = np.asarray(Image.open(O / f"{name}.png").convert("RGB")).astype(float); x.update(mean = round(g.mean(), 1), std = round(g.std(), 1), white = bool(g.min() > 250), sha = hashlib.sha256(g.tobytes()).hexdigest()[:10])
        else: x["error"] = q.stdout[-600:]
    except Exception as ex: x["error"] = repr(ex)[:900]
    x["s"] = round(time.time() - t, 1); print(json.dumps(x)[:600], flush = True); save()
# Results above 65,504: cards whose kernels keep a result in 16 bits. n = this card as it is (32-bit sums), nc = no cooperative matrices, ni = also no integer dot product (16-bit sums, results cut), nf = no 16-bit arithmetic at all (32-bit sums)
SW = {"n": {}, "nc": NC, "ni": {**NC, V + "INTEGER_DOT_PRODUCT": "1"}, "nf": {**NC, V + "INTEGER_DOT_PRODUCT": "1", V + "F16": "1"}}
FAM["flux3ref"] = ({**FAM["flux3"][0], "diffusion-model": ("unsloth/flux-3-image-klein-GGUF", "flux-3-image-klein-BF16.gguf")}, *FAM["flux3"][1:])
FAM["edit"] = ({**FAM["qwen_edit"][0], "llm_vision": ("unsloth/Qwen2.5-VL-7B-Instruct-GGUF", "mmproj-F16.gguf")}, 10, 4, "--flow-shift 3 --ref-image-args resize_vae_to_target=true"); FAM["editref"] = ({**FAM["edit"][0], "diffusion-model": ("unsloth/Qwen-Image-Edit-2511-GGUF", "qwen-image-edit-2511-Q8_0.gguf")}, *FAM["edit"][1:])
ZF = {"vae": FILES["vae"], "llm": FILES["te"]}; FAM["ztq"] = ({"diffusion-model": FILES["turbo"], **ZF}, 8, 1, ""); FAM["ztref"] = ({"diffusion-model": FILES["turbobf"], **ZF}, 8, 1, "")
for n in ("flux3ref", "edit", "editref", "ztq", "ztref"): FILES.update({f"{n}:{k}": v for k, v in FAM[n][0].items()})
ASK = [FOX, MUG, "Portrait of an old fisherman with a grey beard and a yellow raincoat on a harbour pier, soft overcast light, photo", "A narrow market street in the rain at night, neon signs, people with umbrellas, reflections on the ground, photo"]
EDIT = [("door", "Paint the door bright red and keep everything else as it is"), ("street", "Turn the scene into a snowy winter evening with the street lamps on"), ("door", "Place a black cat sitting in front of the door"), ("street", "Turn the photo into a watercolor painting")]
NC1 = [*[(f"klein_{i}_{m}", "flux3ref" if m == "ref" else "flux3", "n" if m == "ref" else m, i) for i in range(4) for m in ("n", "ni", "ref", "nf")], ("m_klein_ni", "flux3", "ni", 0, True), ("m_klein_n", "flux3", "n", 0, True), ("m_klein_nc", "flux3", "nc", 0, True), *[(f"klein_{i}_nc", "flux3", "nc", i) for i in range(4)],
       *[(f"turbo_{i}_{m}", "ztref" if m == "ref" else "ztq", "n" if m == "ref" else m, i) for i in range(4) for m in ("n", "ni", "ref", "nf")], ("m_turbo_ni", "ztq", "ni", 0, True)]
NC2 = [*[(f"edit_{i}_{m}", "editref" if m == "ref" else "edit", "n" if m == "ref" else m, i) for i in range(4) for m in ("n", "ni", "ref")], ("m_edit_ni", "edit", "ni", 0, True), *[(f"edit_{i}_nf", "edit", "nf", i) for i in range(4)], ("edit_0_nc", "edit", "nc", 0)]
def cut(name, fam, mode, i, measure = False):
    x = {"name": name}; r["runs"].append(x); f, steps, cfg, extra = FAM[fam]; t = time.time()
    try:
        import numpy as np
        from PIL import Image
        B.join()
        if not built.get("ok"): raise RuntimeError("not built")
        got = {k: fetch(f"{fam}:{k}") for k in f}; x["fetch_s"] = round(time.time() - t); o = O / f"{name}.png"; e = dict(SW[mode]); w = h = 768; ask = ASK[i]
        if fam.startswith("edit"): im, ask = EDIT[i]; w, h = Image.open(H / f"{im}_s.png").size; extra += f" -r {H / (im + '_s.png')}"
        if measure: e["SD_MEASURE"] = str(O / f"{name}.tsv"); steps = 4
        cmd = [str(ENG / "own0/sd-cli"), *[v for k, q in got.items() for v in (f"--{k}", str(q))], "-p", ask, "-W", str(w), "-H", str(h), "--seed", str(9 + i), "--steps", str(steps), "--cfg-scale", str(cfg), "--diffusion-fa", "--backend", "diffusion=Vulkan0,te=CPU,vae=Vulkan0", *extra.split(), "-o", str(o), "-v"]
        q = subprocess.run(cmd, env = {**env, **e}, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, text = True, errors = "replace", timeout = 1800); (O / f"{name}.log").write_text(q.stdout[-60000:]); x["rc"] = q.returncode; x["sample_s"] = [float(v) for v in re.findall(r"sampling completed, taking ([0-9.]+)s", q.stdout)]; x["card"] = [l[-150:] for l in q.stdout.splitlines() if "matrix cores" in l][:1]
        if o.exists(): g = np.asarray(Image.open(o).convert("RGB")).astype(float); x.update(mean = round(g.mean(), 1), std = round(g.std(), 1), white = bool(g.min() > 250), sha = hashlib.sha256(g.tobytes()).hexdigest()[:10])
        else: x["error"] = q.stdout[-900:]
    except Exception as ex: x["error"] = repr(ex)[:900]
    x["s"] = round(time.time() - t, 1); print(json.dumps(x)[:700], flush = True); save()
# LoKr adapters on the layers whose input is divided. Name of the adapter: file, d = as published (BF16), f = the same numbers as F16
FILES["retro"] = ("noodlecake/Retro_Anime_Painting_lokr-R8-LR2-HIGHNOISEBIAS", "retanimpaint_lkr_8_v2_2500.safetensors"); FILES["pnte"] = ("DoctorDiffusion/Z-Image-Turbo-PNTE-Negative-LoRA", "PNTE_neg_ZiT_A_v1.safetensors"); LD = tmp / "loras"
def adapters():
    import struct, shutil
    import numpy as np
    LD.mkdir(exist_ok = True)
    for k in ("retro", "pnte"):
        s = fetch(k); shutil.copy(s, LD / f"{k}d.safetensors"); b = Path(s).read_bytes(); n = struct.unpack("<Q", b[:8])[0]; h = json.loads(b[8:8 + n]); h.pop("__metadata__", None); o = []; at = 0; big = 0
        for q, v in h.items():
            d = b[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]; kind = v["dtype"]
            if kind in ("BF16", "F32"):
                f = (np.frombuffer(d, "<u2").astype("<u4") << 16).view("<f4") if kind == "BF16" else np.frombuffer(d, "<f4")
                if f.size > 1: big = max(big, float(np.abs(f).max())); d = f.astype("<f2").tobytes(); v["dtype"] = "F16"
                else: d = f.astype("<f4").tobytes(); v["dtype"] = "F32"
            v["data_offsets"] = [at, at + len(d)]; at += len(d); o.append(d)
        j = json.dumps(h).encode(); j += b" " * (-len(j) % 8); (LD / f"{k}f.safetensors").write_bytes(struct.pack("<Q", len(j)) + j + b"".join(o)); r.setdefault("adapters", {})[k] = [len(h), big]
LO = lambda k, s: f"LORA:{k}:{s} "
LOKR = [("none_20", "own0", "q4", LONG, {}, 512, 20), *[(f"{k}{d}_{W(e)}", e, "q4", LO(k + d, s) + LONG, {}, 512, 20) for k, s in (("retro", 1), ("pnte", -0.7)) for d in "df" for e in ("own0", "own1")], ("retro_bf16", "own0", "bf16", LO("retrod", 1) + LONG, {}, 512, 20), ("pnte_bf16", "own0", "bf16", LO("pnted", -0.7) + LONG, {}, 512, 20),
        *[(f"turbo_retro{d}_{W(e)}", e, "turbo", LO("retro" + d, 1), {}, 512, 8) for d in "df" for e in ("own0", "own1")], ("m_retrof_main", "own0", "q4", LO("retrof", 1), ME, 512, 4), ("m_retrof_fix", "own1", "q4", LO("retrof", 1), ME, 512, 4), ("retrof_fix_nocoop", "own1", "q4", LO("retrof", 1) + LONG, NC, 512, 20), ("retrod_main_mug", "own0", "q4", "MUG " + LO("retrod", 1) + LONG, {}, 512, 20), ("retrod_fix_mug", "own1", "q4", "MUG " + LO("retrod", 1) + LONG, {}, 512, 20)]
PLAN = {"lokr": LOKR, "nc1": NC1, "nc2": NC2, "c": CC, "b": BB, "a": A, "survey": SURVEY}[a.plan]
try:
    if a.state == "head":
        r["vk"] = next((l.strip() for l in subprocess.run(["bash", "-c", "vulkaninfo --summary 2>/dev/null | grep -E 'deviceName|driverInfo'"], capture_output = True, text = True).stdout.splitlines()), "")
        B = threading.Thread(target = build, daemon = True); B.start()
        for s in PLAN:
            if (time.time() - T0) / 60 > a.lim: r["cut"] = s[0]; break
            (survey if a.plan == "survey" else cut if a.plan[:2] == "nc" else shot)(*s)
except Exception as e: r["error"] = repr(e)[:900]
r["min"] = round((time.time() - T0) / 60, 1); save(); print("done", r["min"], "min", r.get("error"))
