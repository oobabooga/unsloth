#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""chk.py WORKDIR : is the exact reference of klexvk.py really 32 bit on this GPU? Vulkan and ROCm; 48 numbers of the first 8 products of each kind are computed again in 64 bit from the inputs the GPU used."""
import concurrent.futures as cf, hashlib, json, lzma, os, re, statistics as st, subprocess, sys, tarfile, threading, time, urllib.request, zipfile
W = os.path.abspath(sys.argv[1]); WIN = sys.platform == "win32"; M = W + "/m"; O = W + "/out"; PORT = 18188; [os.makedirs(x, exist_ok=True) for x in (O, M, W + "/k")]; H = os.path.dirname(os.path.abspath(__file__))
TAG = "b13729-mix-2232914"; PK = ("app-%s-windows-x64-vulkan.zip" % TAG, "3914664b9c0fb5f75aa46f1a6a8cfc457a3b7f2b9f6dbadc48593a86601d8b13") if WIN else ("app-%s-linux-x64-vulkan.tar.gz" % TAG, "c4d3aa4d4edaa5baa5fe243d90aa2ae0f1388f6438d4ff8d32a3f68b2deb0a8e")
Q = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/b068eeccbecff93347583944ec4d42bca763b8ce/"; F = [("UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "0a55bfdb706aef740d138c4d1c4c0ac19ca4d715eaf5c37523bb0a028edc20e4"), ("UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")]
def say(*a): x = " ".join(map(str, a)); sys.stdout.write(x + "\n"); sys.stdout.flush(); open(O + "/run.log", "a", encoding="utf-8").write(x + "\n")
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
def get(u, p, want):
    if os.path.exists(p + ".ok") or os.path.exists(p) and (not want or sha(p) == want): open(p + ".ok", "w").write("ok"); return
    for i in range(6):
        if subprocess.run(["curl", "-fsSL", "-C", "-", "--retry", "5", "-o", p + ".part", u]).returncode == 0: break
        time.sleep(15)
    if want and sha(p + ".part") != want: os.remove(p + ".part"); raise SystemExit("STOP: checksum of " + p)
    os.replace(p + ".part", p); open(p + ".ok", "w").write("ok")
get("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (TAG, PK[0]), W + "/" + PK[0], PK[1]); os.makedirs(W + "/p", exist_ok=True); (zipfile.ZipFile(W + "/" + PK[0]).extractall(W + "/p") if WIN else tarfile.open(W + "/" + PK[0]).extractall(W + "/p", filter="tar"))
EXE = next(os.path.join(d, f) for d, _, fs in os.walk(W + "/p") for f in fs if f == "llama-server" + (".exe" if WIN else "")); L = os.path.dirname(EXE)
with cf.ThreadPoolExecutor(3) as ex: list(ex.map(lambda x: get(Q + x[0], M + "/" + os.path.basename(x[0]), x[1]), F))
say("files ready", round(time.monotonic()), "|", TAG, "| gguf", [os.path.getsize(M + "/" + os.path.basename(f)) for f, _ in F])

import shutil; T = W + "/kt"; os.makedirs(T, exist_ok=True); LIM = "LLAMA_QSA_ALLFIT_MAX_TOKENS"
R = "app-%s-linux-x64-rocm-gfx1151.tar.gz" % TAG; get("https://github.com/unslothai/llama.cpp/releases/download/%s/%s" % (TAG, R), W + "/" + R, "d6cb0d5c6842687c5f2b3c691151b5e8f6f1bb5e4c51782bf7adf3da4c90abe1"); os.makedirs(W + "/pr", exist_ok=True); tarfile.open(W + "/" + R).extractall(W + "/pr", filter="tar")
LR = next(d for d, _, fs in os.walk(W + "/pr") if "llama-server" in fs)
for n in ("held", "short"): open(T + "/%s.txt" % n, "wb").write(lzma.open(H + "/%s.txt.xz" % n).read())
bad = 0
for be, D in (("vulkan", L), ("rocm", LR)):
    shutil.copy(H + "/qsakl", D + "/qsakl"); os.chmod(D + "/qsakl", 0o755)
    for held, ctx in (("0", "12288"), ("30000", "40960")):
        for a, x in (("fp32 asked", {"EXACT": "1", LIM: "0"}), ("fp32 asked, limit 64", {"EXACT": "1", LIM: "64"}), ("strict fp32", {"EXACT": "2", LIM: "0"}), ("nothing asked", {"EXACT": "3", LIM: "0"})):
            t = time.time(); lf = O + "/%s_%s_%s" % (be, held, re.sub(r"\W+", "_", a)); E = {k: v for k, v in os.environ.items() if not re.match(r"(LLAMA_|GGML_)", k)}; E.update(GGML_VK_KERNEL_CACHE_DIR=W + "/k", LD_LIBRARY_PATH=D, TH="8", REPS="1", UB="256", KV="f16", CHECK="8", HELD=held, CTX=ctx, VERB="1"); E.update(x)
            try: r = subprocess.run([D + "/qsakl", M + "/" + os.path.basename(F[0][0]), T], env=E, stdout=open(lf + ".txt", "w"), stderr=open(lf + ".log", "w"), cwd=D, timeout=700).returncode
            except subprocess.TimeoutExpired: r = "timeout"
            s = open(lf + ".txt").read(); g = open(lf + ".log", errors="replace").read(); say("ARM", be, "| beside", held, "|", a, "| exit", r, "%d s |" % (time.time() - t), sorted(set(re.findall(r"(?:Vulkan|ROCm|HIP)\d+ (?:model|compute) buffer size", g))), re.findall(r"fp32 products \d+", s))
            for l in s.split("\n"):
                if l.startswith("CHECK"): say(l)
            if r: say(g[-900:]); bad += 1
say("VERDICT KLD check done, arms that failed:", bad)
