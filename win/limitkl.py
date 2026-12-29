#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""klex2.py WORKDIR : klexvk.py again, but with references that are 32 bit: (R) the ROCm package, (V) the Vulkan package without 16-bit shaders (GGML_VK_DISABLE_F16=1). The CHECK lines show the precision of each reference. Limits as before: new at most 1.10x as far from exact as old over the four forms, no form above 1.25x, loss at most 0.005 higher."""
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




for D in (L, LR): shutil.copy(H + "/qsakl", D + "/qsakl"); os.chmod(D + "/qsakl", 0o755)
ref = {"R": W + "/refR.bin", "V": W + "/refV.bin"}; X = {"R": {}, "V": {}}; NOF = {"GGML_VK_DISABLE_F16": "1"}; EX = {"EXACT": "1", "UB": "256", "KV": "f16", "CHECK": "8"}
def go(tag, D, x):
    t = time.time(); lf = O + "/" + tag; E = {k: v for k, v in os.environ.items() if not re.match(r"(LLAMA_|GGML_)", k)}; E.update(GGML_VK_KERNEL_CACHE_DIR=W + "/k", LD_LIBRARY_PATH=D, UB="1024", TH="8", REPS="5", CB="1", VERB="1"); E.update(x)
    r = subprocess.run([D + "/qsakl", M + "/" + os.path.basename(F[0][0]), T], env=E, stdout=open(lf + ".txt", "w"), stderr=open(lf + ".log", "w"), cwd=D, timeout=2400).returncode; s = open(lf + ".txt").read()
    say("RUN", tag, "exit", r, "%d s" % (time.time() - t), re.findall(r"fp32 products \d+", s))
    for l in s.split("\n"):
        if l.startswith("CHECK"): say(l)
    if r: say(open(lf + ".log", errors="replace").read()[-900:])
    return rd(s) if "QSAKL DONE" in s else None
for g, e in (("alone", dict(HELD="0", CTX="12288")), ("beside", dict(HELD="30000", CTX="40960"))):
    er = go(g + "_exact_R", LR, {**EX, **e, LIM: "0", "SAVE": ref["R"]}); ev = go(g + "_exact_V", L, {**EX, **NOF, **e, LIM: "0", "SAVE": ref["V"], "REF": ref["R"]}); go(g + "_exactnew_V", L, {**EX, **NOF, **e, LIM: "64", "REF": ref["V"]})
    say("REFS", g, "V against R", "mean KLD %.6f" % (sum(x[2] for x in ev) / len(ev)) if ev else None)
    for kv in ("f16", "q8_0"):
        f = g + "_" + kv; X["R"][f, "exact"] = er; X["V"][f, "exact"] = ev
        for a, x in (("old", {LIM: "0"}), ("new", {LIM: "64"}), ("noise1", {LIM: "0", "SEED": "1"})):
            for r in ("R", "V"): X[r][f, a] = go("%s_%s_%s" % (f, a, r), L, {**e, "KV": kv, **x, "REF": ref[r]})
import builtins; _p = print; builtins.print = lambda *a, **k: say(*a)
for r in ("R", "V"): say("== REFERENCE", r); judge(X[r])
builtins.print = _p; [os.path.exists(p) and os.remove(p) for p in ref.values()]; say("VERDICT KLD done")
