#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""klexvk.py WORKDIR : Qwen4-35B-A3B UD-IQ3_XXS, Vulkan: which way is closer to an exact reference (no flash attention, fp32 products, 32-bit K/V, steps of 256): old (LLAMA_QSA_ALLFIT_MAX_TOKENS=0) or new (64)? One chat alone and beside 30,000 tokens, 16-bit and 8-bit K/V, prompts of 300 to 8,192 tokens, five texts each."""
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

def rd(t):
    return [(int(a), int(b), float(c), float(d), int(e), int(f), float(g)) for a, b, c, d, e, f, g in re.findall(r"^P (\d+) (\d+) kld (\S+) prompt (\S+) .*? top (\d+) of (\d+) nll (\S+)", t, re.M)]


def judge(X):
    """the limits, written before the run: new at most 1.10x as far from exact as old over the four forms, no form above 1.25x, loss at most 0.005 higher"""
    F = sorted({f for f, a in X}); T = {}; bad = []
    for f in F:
        for a in ("old", "new", "exact_new", "noise1", "noise2"):
            L = X.get((f, a))
            if L: T[f, a] = (sum(x[2] for x in L) / len(L), sum(x[4] for x in L), sum(x[5] for x in L), sum(x[6] for x in L) / len(L)); print("KLEX %-10s %-9s to the exact reference: mean KLD %.6f other first choice %d of %d loss of the real text %.5f" % ((f, a) + T[f, a]), flush=True)
        if X.get((f, "exact")): print("KLEX %-10s exact     loss of the real text %.5f" % (f, sum(x[6] for x in X[f, "exact"]) / len(X[f, "exact"])), flush=True)
        if (f, "old") in T and (f, "new") in T:
            r = T[f, "new"][0] / T[f, "old"][0]; w = sum(n[2] < o[2] for n, o in zip(X[f, "new"], X[f, "old"])); d = T[f, "new"][3] - T[f, "old"][3]
            print("KLEX %-10s new / old %.3f, new closer in %d of %d texts, loss %+.5f" % (f, r, w, len(X[f, "new"]), d), flush=True)
            if r > 1.25: bad.append("%s KLD %.2fx" % (f, r))
        if (f, "noise1") in T and not any(x[3] for x in X[f, "noise1"]): bad.append(f + " noise not in the prompts")
    G = [f for f in F if (f, "old") in T and (f, "new") in T]
    if len(G) < 4: return print("VERDICT1194 VOID, forms with both ways:", G, flush=True)
    o, n = (sum(T[f, a][0] for f in G) / len(G) for a in ("old", "new")); d = sum(T[f, "new"][3] - T[f, "old"][3] for f in G) / len(G)
    print("VERDICT1194 %s: new way %.6f, old way %.6f from the exact reference (%.3fx, limit 1.10), loss %+.5f (limit 0.005), %d places each; %s" % ("EQUAL OR CLOSER" if n <= 1.10 * o and d <= .005 and not bad else "WORSE", n, o, n / o, d, sum(T[f, "new"][2] for f in G), bad), flush=True)



import shutil; T = W + "/kt"; os.makedirs(T, exist_ok=True); X = {}; ref = W + "/ref.bin"; LIM = "LLAMA_QSA_ALLFIT_MAX_TOKENS"; shutil.copy(H + "/qsakl", L + "/qsakl"); os.chmod(L + "/qsakl", 0o755)
for n in ("held", "short"): open(T + "/%s.txt" % n, "wb").write(lzma.open(H + "/%s.txt.xz" % n).read())
for f, e in (("alone_f16", dict(HELD="0", CTX="12288", KV="f16")), ("beside_f16", dict(HELD="30000", CTX="40960", KV="f16")), ("alone_q8", dict(HELD="0", CTX="12288", KV="q8_0")), ("beside_q8", dict(HELD="30000", CTX="40960", KV="q8_0"))):
    ex = dict(EXACT="1", UB="256", KV="f16")   # EXACT sets 32-bit K/V itself
    for a, x in (("exact", dict(ex, SAVE=ref, **{LIM: "0"})), ("exact_new", dict(ex, **{LIM: "64"})), ("old", {LIM: "0"}), ("new", {LIM: "64"}), ("noise1", {LIM: "0", "SEED": "1"}), ("noise2", {LIM: "0", "SEED": "2"})):
        t = time.time(); x = dict(x) if a == "exact" else dict(x, REF=ref); lf = O + "/%s_%s" % (f, a); E = {k: v for k, v in os.environ.items() if not re.match(r"(LLAMA_|GGML_)", k)}; E.update(GGML_VK_KERNEL_CACHE_DIR=W + "/k", LD_LIBRARY_PATH=L, UB="1024", TH="8", REPS="5", CB="1", VERB="1"); E.update(e); E.update(x)
        r = subprocess.run([L + "/qsakl", M + "/" + os.path.basename(F[0][0]), T], env=E, stdout=open(lf + ".txt", "w"), stderr=open(lf + ".log", "w"), cwd=L, timeout=2400).returncode; s = open(lf + ".txt").read(); X[f, a] = rd(s) if "QSAKL DONE" in s else None
        say(f, a, "exit", r, "%d s" % (time.time() - t), s.strip().split("\n")[-2:], sorted(set(re.findall(r"Vulkan\d compute buffer size\s*=\s*\S+", open(lf + ".log", errors="replace").read())))[:3])
        if r: say(open(lf + ".log", errors="replace").read()[-900:])
import builtins; _p = print; builtins.print = lambda *a, **k: say(*a); judge(X); builtins.print = _p; os.path.exists(ref) and os.remove(ref); say("VERDICT KLD done")
