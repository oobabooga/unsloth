#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""limitkl.py WORKDIR KV UB : Qwen4-35B-A3B UD-Q4_K_XL, Vulkan: KLD of LLAMA_QSA_ALLFIT_MAX_TOKENS=64 against the launch without it, beside three runs with noise of one millionth on the input. 32 prompts of 100 to 1,900 tokens beside a chat of 30,000 tokens, whole vocabulary, 2,560 positions.
Limits, written before the run: PASS = mean KLD below 1.5x of the largest noise run and the text not less likely by more than the noise moves it (0.005 allowed at least)."""
import concurrent.futures as cf, hashlib, json, lzma, os, re, statistics as st, subprocess, sys, tarfile, threading, time, urllib.request, zipfile
W = os.path.abspath(sys.argv[1]); WIN = sys.platform == "win32"; M = W + "/m"; O = W + "/out"; PORT = 18188; [os.makedirs(x, exist_ok=True) for x in (O, M, W + "/k")]; H = os.path.dirname(os.path.abspath(__file__))
TAG = "b13729-mix-2232914"; PK = ("app-%s-windows-x64-vulkan.zip" % TAG, "3914664b9c0fb5f75aa46f1a6a8cfc457a3b7f2b9f6dbadc48593a86601d8b13") if WIN else ("app-%s-linux-x64-vulkan.tar.gz" % TAG, "c4d3aa4d4edaa5baa5fe243d90aa2ae0f1388f6438d4ff8d32a3f68b2deb0a8e")
Q = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/b068eeccbecff93347583944ec4d42bca763b8ce/"; F = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce"), ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")]
def say(*a): x = " ".join(map(str, a)); print(x, flush=True); open(O + "/run.log", "a", encoding="utf-8").write(x + "\n")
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

KV, UB = sys.argv[2:4]; T = W + "/kt"; os.makedirs(T, exist_ok=True)
for n in ("held", "short"): open(T + "/%s.txt" % n, "wb").write(lzma.open(H + "/%s.txt.xz" % n).read())
import shutil; shutil.copy(H + "/qsakl", L + "/qsakl"); os.chmod(L + "/qsakl", 0o755)
for held in ("30000",):
    # exact: attention as separate products with fp32 sums and 32-bit K/V, no flash attention. Which way is closer to it?
    for a, r_, w_, x in (("exact", None, "A", dict(EXACT="1")), ("exact_again", "A", None, dict(EXACT="1")), ("today", "A", None, {}), ("limit", "A", None, dict(LLAMA_QSA_ALLFIT_MAX_TOKENS="64")), ("exact_limit", "A", None, dict(EXACT="1", LLAMA_QSA_ALLFIT_MAX_TOKENS="64")), ("noise1", "A", None, dict(SEED="1")), ("noise2", "A", None, dict(SEED="2"))):
        t = time.time(); f = O + "/kl_%s_%s_%s" % (KV, held, a); e = {k: v for k, v in os.environ.items() if not re.match(r"(LLAMA_|GGML_)", k)}
        e.update(GGML_VK_KERNEL_CACHE_DIR=W + "/k", LD_LIBRARY_PATH=L, UB=UB, **({} if a[:5] == "exact" else {"KV": KV}), CTX="40960", HELD=held, TH="8", REPS="13", VERB="1", **x, **({"REF": W + "/ref%s.bin" % r_} if r_ else {"SAVE": W + "/ref%s.bin" % w_}))
        p = subprocess.run([L + "/qsakl", M + "/" + os.path.basename(F[0][0]), T], env=e, stdout=open(f + ".txt", "w"), stderr=open(f + ".log", "w"), cwd=L, timeout=2400); X = open(f + ".txt").read()
        if p.returncode: say("STOP", a, p.returncode, open(f + ".log", errors="replace").read()[-900:]); sys.exit(1)
        R = re.findall(r"^P (\d+) (\d+) kld (\S+) .*? largest (\S+) top (\d+) of (\d+) nll (\S+) ref (\S+)", X, re.M)
        if r_: say("| %s | other chat %s | %s | mean KLD %.6f | largest %.4f | other first choice %d of %d | less likely by %.5f |" % (KV, held, a, sum(float(l[2]) for l in R) / len(R), max(float(l[3]) for l in R), sum(int(l[4]) for l in R), sum(int(l[5]) for l in R), sum(float(l[6]) - float(l[7]) for l in R) / len(R)), "fp32 products", re.findall(r"fp32 products (\d+)", X), "per prompt", [float(l[2]) for l in R])
[os.remove(W + "/ref%s.bin" % x) for x in "A"]; say("VERDICT KLD", KV, "DONE")
