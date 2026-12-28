#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ci_poison.py WORK VK - OLD : runs poison (kit) with the public Vulkan package on a Strix Halo machine: a small model and NemoChonk UD-IQ2_XXS"""
import glob, os, re, shutil, subprocess as sp, sys
W, VK = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]); OUT = W + "/out"; os.makedirs(OUT, exist_ok=True); os.makedirs(W + "/m", exist_ok=True); d = os.path.dirname(glob.glob(VK + "/**/llama-server", recursive=True)[0]); shutil.copy(W + "/nanfind", d + "/poison"); os.chmod(d + "/poison", 0o755)
def get(url, n):
    p = W + "/m/" + n; r = sp.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", p, url]).returncode; print("got", n, os.path.getsize(p), "rc", r, flush=True); return p
M = [("qwen3", get("https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf", "q.gguf"), (330, 1000, 2100, 3000)), ("nemochonk", get("https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf", "n.gguf"), (330, 1000, 2300, 3000))]
base = {k: v for k, v in os.environ.items() if not re.search("TOKEN|SECRET|GGML_|LLAMA_", k)}; base["LD_LIBRARY_PATH"] = d
for name, m, Ns in M:
    for arm, e in (("shipped", {}), ("LLAMA_KV_FINITE=1", {"LLAMA_KV_FINITE": "1"}), ("no coopmat", {"GGML_VK_DISABLE_COOPMAT": "1", "GGML_VK_DISABLE_COOPMAT2": "1"})):
        for N in Ns:
            r = sp.run([d + "/poison", m, str(N)], env={**base, **e}, stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace", timeout=900); open(OUT + "/%s_%s_%d.log" % (name, arm.split("=")[0].replace(" ", ""), N), "w").write(r.stdout); L = [l for l in r.stdout.splitlines() if l.startswith("VERDICT")]; g = [l for l in r.stdout.splitlines() if "ggml_vulkan: 0" in l]
            print(name, "|", arm, "|", L[0] if L else "NO VERDICT rc %d %s" % (r.returncode, r.stdout[-400:]), flush=True)
    print(g[:1], flush=True)
print("=== DONE")
