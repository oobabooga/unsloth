#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_alloc.py --work DIR: the allocator fix, first commit alone, on the published source of b13559-mix-79559e3. CPU only.
Rule (written before the run): test-alloc fails on the base and passes with the fix; the work buffers of every model, from its header, grow by at most 8 MiB
at steps 512 and 2,048 (an empty cell is VOID); test-llama-archs has the same verdicts and no more graph reallocations than the base."""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time, urllib.request as U
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); W = ap.parse_args().work
O = W + "/out"; S = W + "/alsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); os.makedirs(S, exist_ok=True); os.makedirs(W + "/dl", exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x): print("%6.0f" % (time.time() - T0), *x, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
def run(c, name, env=None, t=3000):
    a0 = time.time()
    try: p = subprocess.run(["bash", "-o", "pipefail", "-c", c], capture_output=True, text=True, errors="replace", env=dict(os.environ, **(env or {})), timeout=t); o, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e: o, rc = "TIMEOUT", -99
    open(O + "/" + name + ".log", "w").write("rc %d\n" % rc + o); log(name, "rc", rc, "%.0f s" % (time.time() - a0)); return rc, o
def need(rc, o, what):
    if rc: log("STOP", what, "\n".join(re.findall(r".*error.*", o)[:12]) or o[-1500:]); save(); sys.exit(3)
def get(u, d, sha=None, rng=None):
    for i in range(8):
        try:
            b = U.urlopen(U.Request(u, headers=dict({"User-Agent": "bench-fetch/1.0"}, **({"Range": rng} if rng else {}))), timeout=120).read()
            if sha in (None, hashlib.sha256(b).hexdigest()): open(d, "wb").write(b); return d
        except Exception as e: log("retry", repr(e)[:200]); time.sleep(10)
    log("DL_FAIL", u); sys.exit(4)
TAG = "b13559-mix-79559e3"; tgz = get("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), W + "/dl/src.tgz", "6800cdf702e20f750820c6efc9139dcbd7baa1f7207671100162f43aa5646005")
need(*run("tar xzf %s -C %s --strip-components=1 && cd %s && patch -p1 -F3 < %s/pub_alloc_tests.patch" % (tgz, S, S, H), "unpack"), "unpack")
cm = open(S + "/tests/CMakeLists.txt").read(); shutil.copy(H + "/mem233.cpp", S + "/tests/mem233.cpp"); open(S + "/tests/CMakeLists.txt", "a").write("\nllama_build(mem233.cpp)\n")
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
p = S + "/ggml/src/ggml-backend.cpp"; s = open(p).read(); a = 'GGML_ABORT("%s: unexpected graph reallocation'; log("reallocation line", s.count(a)); open(p, "w").write(s.replace(a, 'fprintf(stderr, "R233_REALLOC %s: unexpected graph reallocation'))   # count, do not stop
if not (shutil.which("cmake") and shutil.which("ninja")): run("python3 -m venv %s/vb && %s/vb/bin/python -m pip install -q cmake ninja" % (W, W), "pip_cmake"); os.environ["PATH"] = W + "/vb/bin:" + os.environ["PATH"]
need(*run("cmake -S %s -B %s -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_OPENMP=OFF -DLLAMA_WERROR=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CCACHE=OFF" % (S, B), "cmake"), "cmake")
MODELS = [("Qwen4-35B-A3B-GGUF", "UD-Q4_K_XL"), ("gemma-4-26B-A4B-it-GGUF", "gemma-4-26B-A4B-it-UD-Q4_K_XL"), ("gemma-4-E4B-it-GGUF", "UD-Q4_K_XL"), ("Inkling-2-Mini-GGUF", "Inkling-2-Mini-UD-Q4_K_XL"), ("Qwen3.8-27B-GGUF", "Qwen3.8-27B-UD-Q4_K_XL"), ("Muse-Glimmer-1.5-30B-GGUF", "Muse-Glimmer-1.5-30B-UD-Q4_K_XL"), ("Qwen3.5-9B-GGUF", "Qwen3.5-9B-UD-Q4_K_XL")]
hd = []
for repo, pat in MODELS:
    get("https://huggingface.co/api/models/unsloth/%s?blobs=true" % repo, W + "/dl/m.json"); sib = json.load(open(W + "/dl/m.json"))["siblings"]
    fs = sorted([(x["rfilename"], x["size"]) for x in sib if pat in x["rfilename"] and x["rfilename"].endswith(".gguf") and not re.search("mmproj|MTP|mtp|dflash|dspark", x["rfilename"])])
    if not fs: log("no file", repo); R["header " + repo] = "missing"; continue
    if "-of-" not in fs[0][0]: fs = fs[:1]
    for k, f in enumerate(fs):   # every part of a split file: first 64 MiB, the rest is a hole
        d = W + "/dl/" + f[0].split("/")[-1]; get("https://huggingface.co/unsloth/%s/resolve/main/%s" % (repo, f[0]), d, rng="bytes=0-67108863"); os.truncate(d, f[1]); hd += [d] if k == 0 else []
log("headers", len(hd)); NOGPU = {"HIP_VISIBLE_DEVICES": "", "GGML_VK_VISIBLE_DEVICES": "", "GGML_SCHED_DEBUG_REALLOC": "1"}
def arm(n):
    need(*run("ninja -C %s -j %d test-alloc mem233 test-llama-archs" % (B, min(8, os.cpu_count())), "build_" + n), "build " + n)
    rc, o = run(B + "/bin/test-alloc", "alloc_" + n, NOGPU, 600); r = R[n] = dict(alloc=[rc] + re.findall(r".*(?:ASSERT|OK|passed).*", o)[-2:], mem={})
    rc, o = run(B + "/bin/test-llama-archs", "arch_" + n, NOGPU, 5400); r["arch"] = dict(rc=rc, realloc=o.count("R233_REALLOC"), ok=len(re.findall(r"(?:Dense|MoE|Looped).*?OK", o)), fail=o.count("FAIL"))
    for d in hd:
        for ub in (512, 2048): rc, o = run("%s/bin/mem233 %s 0 %d" % (B, d, ub), "mem", dict(NOGPU, GGML_SCHED_DEBUG_REALLOC="0"), 900); r["mem"]["%s ub %d" % (os.path.basename(d)[:34], ub)] = [int(x) for x in re.findall(r"compute (\d+)", o)] or o[-200:]
    log(n, json.dumps(r)); save()
arm("base"); need(*run("cd %s && patch -p1 -F3 < %s/pub_alloc1.patch" % (S, H), "patch_fix"), "patch"); arm("fix"); b, f = R["base"], R["fix"]; grow = {}; void = []
for k, v in b["mem"].items():
    w = f["mem"][k]
    if isinstance(v, str) or isinstance(w, str) or not sum(v): void.append(k); continue
    grow[k] = round((sum(w) - sum(v)) / 2**20, 2)
J = {"red then green": b["alloc"][0] != 0 and f["alloc"][0] == 0, "growth MiB": grow, "void cells": void, "memory": not void and bool(grow) and max(grow.values()) <= 8, "archs": f["arch"]["ok"] == b["arch"]["ok"] > 0 and f["arch"]["fail"] <= b["arch"]["fail"] and f["arch"]["realloc"] <= b["arch"]["realloc"]}
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("PASS" if J["red then green"] and J["memory"] and J["archs"] else "FAIL", flush=True); print("RUN_AL DONE", flush=True)
