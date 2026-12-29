#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ci_enc.py WORK VK KIT : the picture encoder of NemoChonk alone (kit enc.cpp), public Vulkan package against the processor, thirteen pictures"""
import glob, os, re, shutil, subprocess as sp, sys
W, VK, K = (os.path.abspath(x) for x in sys.argv[1:4]); X = ".exe" if os.name == "nt" else ""; OUT, M = W + "/out", W + "/m"; os.makedirs(OUT, exist_ok=True); os.makedirs(M + "/ref", exist_ok=True); d = os.path.dirname(glob.glob(VK + "/**/llama-server" + X, recursive=True)[0]); exe = d + "/enc" + X; shutil.copy(W + "/nanfind" + X, exe); os.chmod(exe, 0o755)
def get(url, n):
    p = M + "/" + n; r = sp.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", p, url]).returncode; print("got", n, os.path.getsize(p), "rc", r, flush=True); return p
R = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/"
voc, f16 = get(R + "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "v.gguf"), get(R + "mmproj-F16.gguf", "f16.gguf")
H = "https://huggingface.co/unsloth/"; two = {"ministral": ("Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-UD-IQ1_S.gguf", "Ministral-3-3B-Instruct-2512-GGUF/resolve/main/mmproj-F16.gguf"), "qwen35": ("Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-UD-IQ2_XXS.gguf", "Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf"), "gemma4": ("gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf", "gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf")}
F2 = {n: (get(H + a, n + ".gguf"), get(H + b, n + "_mm.gguf")) for n, (a, b) in two.items()}
frame = get("https://gist.githubusercontent.com/farezv/db27b75accde100e6af757b779df3845/raw/7df4a48f9dac066381719fc27f64454fe86d9d0d/frame.png", "frame.png"); P = [frame] + sorted(glob.glob(K + "/kit/img/*.png"))
base = {k: v for k, v in os.environ.items() if not re.search("TOKEN|SECRET|GGML_|LLAMA_", k)}; base["LD_LIBRARY_PATH"] = d; base["PATH"] = d + os.pathsep + base.get("PATH", "")
rocm = W + "/rocm"; os.makedirs(rocm, exist_ok=True); sp.run("curl -sSfL --retry 5 https://github.com/unslothai/llama.cpp/releases/download/b13729-mix-2232914/app-b13729-mix-2232914-linux-x64-rocm-gfx1151.tar.gz | tar xz -C " + rocm, shell=True, check=True); rd = os.path.dirname(glob.glob(rocm + "/**/llama-server", recursive=True)[0]); shutil.copy(exe, rd + "/enc")

few = [p for p in P if any(x in p for x in ("gray", "shot_dark_1008", "news", "tiger", "shot_white_1008"))]
off = {"GGML_CUDA_DISABLE_FUSION": "1"}; prod = {"GGML_HIP_MM_F32_WMMA": "0", "GGML_HIP_MMQ_F16_WMMA": "0"}
JOBS = [("nemochonk", (voc, f16), P, [("rocm", {}), ("rocm, flash attention off", {"NOFA": "1"}), ("rocm, no fused operations", off), ("rocm, own product kernels off", prod), ("rocm, recorded graphs off", {"GGML_CUDA_DISABLE_GRAPHS": "1"}), ("rocm, all off", {"NOFA": "1", "GGML_CUDA_DISABLE_GRAPHS": "1", **off, **prod}), ("vulkan", {}), ("vulkan, flash attention off", {"NOFA": "1"})])]
JOBS += [(n, f, few, [("rocm", {}), ("rocm, flash attention off", {"NOFA": "1"}), ("rocm, all off", {"NOFA": "1", "GGML_CUDA_DISABLE_GRAPHS": "1", **off, **prod}), ("vulkan", {})]) for n, f in F2.items()]
for model, (v, mm), pics, arms in JOBS:
    T = {}; ref = M + "/ref_" + model; os.makedirs(ref, exist_ok=True)
    for name, e in [("processor", {"VIT_CPU": "1", "ENC_DUMP": ref})] + arms:
        on = name.startswith("rocm")
        r = sp.run([rd + "/enc" if on else exe, v, mm] + pics, env={**base, "NOCB": "1", "ENC_REF": ref, **e, **({"LD_LIBRARY_PATH": rd} if on else {})}, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace", timeout=3000); open(OUT + "/" + re.sub("[^a-z0-9]+", "_", (model + "_" + name).lower()) + ".log", "w").write(r.stdout)
        for m in re.finditer(r"^REF (\S+) tokens without a number (\d+) .*mean (\S+) . relative difference ([0-9.e+-]+)$", r.stdout, re.M): T.setdefault(m[1], {})[name] = "%.4f%s" % (float(m[4]), " NaN" + m[2] if m[2] != "0" else "")
        if r.returncode or name != "processor" and not any(name in t for t in T.values()): print("RC", model, name, r.returncode, r.stdout[-600:])
    print("#### " + model + " | relative difference to the processor\n   picture | " + " | ".join(n for n, _ in arms))
    for p, t in T.items(): print("   %-26s | " % p + " | ".join(t.get(n, "-") for n, _ in arms), flush=True)
print("=== DONE")
