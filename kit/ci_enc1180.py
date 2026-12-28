#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ci_enc.py WORK VK KIT : the picture encoder of NemoChonk alone (kit enc.cpp), public Vulkan package against the processor, thirteen pictures"""
import glob, os, re, shutil, subprocess as sp, sys
W, VK, K = (os.path.abspath(x) for x in sys.argv[1:4]); X = ".exe" if os.name == "nt" else ""; OUT, M = W + "/out", W + "/m"; os.makedirs(OUT, exist_ok=True); os.makedirs(M + "/ref", exist_ok=True); d = os.path.dirname(glob.glob(VK + "/**/llama-server" + X, recursive=True)[0]); exe = d + "/enc" + X; shutil.copy(W + "/nanfind" + X, exe); os.chmod(exe, 0o755)
def get(url, n):
    p = M + "/" + n; r = sp.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", p, url]).returncode; print("got", n, os.path.getsize(p), "rc", r, flush=True); return p
R = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/"
voc, f16, bf16 = get(R + "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "v.gguf"), get(R + "mmproj-F16.gguf", "f16.gguf"), get(R + "mmproj-BF16.gguf", "bf16.gguf")
frame = get("https://gist.githubusercontent.com/farezv/db27b75accde100e6af757b779df3845/raw/7df4a48f9dac066381719fc27f64454fe86d9d0d/frame.png", "frame.png"); P = [frame] + sorted(glob.glob(K + "/kit/img/*.png"))
base = {k: v for k, v in os.environ.items() if not re.search("TOKEN|SECRET|GGML_|LLAMA_", k)}; base["LD_LIBRARY_PATH"] = d; base["PATH"] = d + os.pathsep + base.get("PATH", "")
rocm = W + "/rocm"; os.makedirs(rocm, exist_ok=True); sp.run("curl -sSfL --retry 5 https://github.com/unslothai/llama.cpp/releases/download/b13729-mix-2232914/app-b13729-mix-2232914-linux-x64-rocm-gfx1151.tar.gz | tar xz -C " + rocm, shell=True, check=True); rd = os.path.dirname(glob.glob(rocm + "/**/llama-server", recursive=True)[0]); shutil.copy(exe, rd + "/enc")
for name, m, e in (("processor", f16, {"VIT_CPU": "1", "ENC_DUMP": M + "/ref"}), ("rocm as shipped", f16, {"NOCB": "1", "ROCM": "1", "ENC_REP": "2"}), ("rocm fp32", f16, {"NOCB": "1", "ROCM": "1", "ENC_REP": "2", "ACC": "F32"}), ("rocm fp16", f16, {"NOCB": "1", "ROCM": "1", "ENC_REP": "2", "ACC": "F16"}), ("vulkan as shipped", f16, {"NOCB": "1", "ENC_REP": "2"}), ("vulkan fp16 sums", f16, {"NOCB": "1", "ENC_REP": "2", "ACC": "F16"})):
    if "ENC_DUMP" not in e: e["ENC_REF"] = M + "/ref"
    r = sp.run([rd + "/enc" if "ROCM" in e else exe, voc, m] + P, env={**base, **e, **({"LD_LIBRARY_PATH": rd} if "ROCM" in e else {})}, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace", timeout=3000); open(OUT + "/" + re.sub("[^a-z0-9]+", "_", name.lower()) + ".log", "w").write(r.stdout); print("== " + name + " rc %d" % r.returncode)
    for l in r.stdout.splitlines():
        if re.match("ACC|ENC|REF|HIT|    src", l) or "ggml_vulkan: 0" in l or "ROCm0" in l: print("  ", re.sub(r" RESHAPE [^;]*;", "", l)[:420])
    sys.stdout.flush()
print("=== DONE")
