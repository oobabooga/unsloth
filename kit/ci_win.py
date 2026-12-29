#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""ci_enc.py WORK VK KIT : the picture encoder of NemoChonk alone (kit enc.cpp), public Vulkan package against the processor, thirteen pictures"""
import glob, os, re, shutil, subprocess as sp, sys
W, OURS, UP, K = (os.path.abspath(x) for x in sys.argv[1:5]); OUT, M = W + "/out", W + "/m"; os.makedirs(OUT, exist_ok=True); os.makedirs(M, exist_ok=True); D = {}
for n, d, x in (("ours", OURS, "enc_ours.exe"), ("upstream", UP, "enc_up.exe")):
    q = [os.path.dirname(f) for f in glob.glob(d + "/**/*mtmd.dll", recursive=True)][0]; shutil.copy(W + "/" + x, q + "/enc.exe"); D[n] = q; print(n, q, [os.path.basename(f) for f in glob.glob(q + "/ggml-*.dll")])
new = []
for f in os.listdir(D["ours"]):   # the upstream package has no ROCm runtime of its own: take the one of our package
    if re.match("ggml|llama|mtmd|common|enc", f.replace("lib", "", 1) if f.startswith("lib") else f) or f.endswith(".exe") or os.path.exists(D["upstream"] + "/" + f): continue
    x = D["ours"] + "/" + f; (shutil.copytree if os.path.isdir(x) else shutil.copy)(x, D["upstream"] + "/" + f); new.append(f)
print("copied beside upstream:", new, flush=True)
def get(url, n):
    p = M + "/" + n; r = sp.run(["curl", "-sSfL", "--retry", "5", "-C", "-", "-o", p, url]).returncode; print("got", n, os.path.getsize(p), "rc", r, flush=True); return p
R = "https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/"
voc, f16 = get(R + "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "v.gguf"), get(R + "mmproj-F16.gguf", "f16.gguf")
H = "https://huggingface.co/unsloth/"; two = {"ministral": ("Ministral-3-3B-Instruct-2512-GGUF/resolve/main/Ministral-3-3B-Instruct-2512-UD-IQ1_S.gguf", "Ministral-3-3B-Instruct-2512-GGUF/resolve/main/mmproj-F16.gguf"), "qwen35": ("Qwen3.5-2B-GGUF/resolve/main/Qwen3.5-2B-UD-IQ2_XXS.gguf", "Qwen3.5-2B-GGUF/resolve/main/mmproj-F16.gguf"), "gemma4": ("gemma-4-E2B-it-GGUF/resolve/main/gemma-4-E2B-it-Q4_0.gguf", "gemma-4-E2B-it-GGUF/resolve/main/mmproj-F16.gguf")}
F2 = {n: (get(H + a, n + ".gguf"), get(H + b, n + "_mm.gguf")) for n, (a, b) in two.items()}
P = sorted(glob.glob(K + "/kit/img/*.png")); few = [p for p in P if any(x in p for x in ("gray", "shot_dark_1008", "news", "tiger", "shot_white_1008"))]

base = {k: v for k, v in os.environ.items() if not re.search("TOKEN|SECRET|GGML_|LLAMA_", k)}
for model, (v, mm) in [("nemochonk", (voc, f16)), ("ministral", F2["ministral"]), ("qwen35", F2["qwen35"])]:
    T = {}; ref = M + "/ref_" + model; os.makedirs(ref, exist_ok=True); names = []
    for name, d, e in [("processor", "ours", {"VIT_CPU": "1", "ENC_DUMP": ref}), ("ours rocm", "ours", {}), ("ours rocm, flash attention off", "ours", {"NOFA": "1"}), ("upstream rocm", "upstream", {}), ("upstream rocm, flash attention off", "upstream", {"NOFA": "1"})]:
        names.append(name); r = sp.run([D[d] + "/enc.exe", v, mm] + few, env={**base, "PATH": D[d] + os.pathsep + base.get("PATH", ""), "NOCB": "1", "ENC_REF": ref, **e}, cwd=D[d], stdout=sp.PIPE, stderr=sp.STDOUT, text=True, errors="replace", timeout=3000); open(OUT + "/" + re.sub("[^a-z0-9]+", "_", (model + "_" + name).lower()) + ".log", "w").write(r.stdout)
        for m in re.finditer(r"^REF (\S+) tokens without a number (\d+) .*mean (\S+) . relative difference ([0-9.e+-]+)$", r.stdout, re.M): T.setdefault(m[1], {})[name] = "%.4f%s" % (float(m[4]), " NaN" + m[2] if m[2] != "0" else "")
        if r.returncode or name != "processor" and not any(name in t for t in T.values()): print("RC", model, name, r.returncode, r.stdout[-700:])
        if "rocm" in name and "ROCm0" not in r.stdout: print("VOID: no card", model, name, [l for l in r.stdout.splitlines() if "load_backend" in l][:6])
        print("  ", model, name, "|", " ".join(re.findall(r"ROCm\d[^\n]{0,90}", r.stdout)[:1]))
    print("#### " + model + " | relative difference to our processor run\n   picture | " + " | ".join(names[1:]))
    for p, t in T.items(): print("   %-26s | " % p + " | ".join(t.get(n, "-") for n in names[1:]), flush=True)
print("=== DONE")
