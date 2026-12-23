#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""bis.py: Gemma-4-26B 32K prompts on gfx1151 ROCm, published b13171-mix-036ab38 against published b13559-mix-1d48f73: which change costs prompt speed.
r15x = the published b13559 package with libggml-hip.so rebuilt here from the published source; r15m = the same without the per-tile fp32 value sum (sum.patch reversed).
Public files only, sha256 checked, no token. Result: out/SUMMARY.md, out/rows.json, out/kern.json."""
import collections, concurrent.futures as cf, glob, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = V.log
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; A, B = "b13171-mix-036ab38", "b13559-mix-1d48f73"; PK = "app-%s-linux-x64-rocm-gfx1151.tar.gz"
HF = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/"
F = [(REL % A + PK % A, "a.tgz", "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b"), (REL % B + PK % B, "b.tgz", "5de7ebeff405a6fbc7d4d07875d333bb7756896a60d574fad8e7b215628d1d0f"),
     (REL % B + "llama.cpp-source-%s.tar.gz" % B, "s.tgz", "d871ab72922612644c0429f528e275a5e6f88d1258c90573e2cf209f3a33601c"),
     (HF + "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"), (HF + "mtp-gemma-4-26B-A4B-it.gguf", "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")]
void, rows = [], []; PORT = 18461; PL = json.load(open(HERE + "/plans.json")); TX = json.load(open(HERE + "/prompts.json"))["rounds"]
P = lambda *x: os.path.join(W, "m", *x)


def build(bins):
    S = os.path.join(W, "src"); tarfile.open(P("s.tgz")).extractall(S); S = os.path.join(S, os.listdir(S)[0]); D = os.path.join(W, "build"); C = "/opt/rocm/lib/llvm/bin/clang"
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_CXX_FLAGS=-I/opt/rocm/include -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON -DCMAKE_PREFIX_PATH=/opt/rocm").split() + ["-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++"]
    if V.run(["cmake", "-S", S, "-B", D] + fl, O + "/cmake.log"): void.append("cmake"); return
    for b in ("r15x", "r15m"):
        t = time.time()
        if b == "r15m" and V.run(["patch", "-R", "-p1", "-d", S, "-i", HERE + "/sum.patch"], O + "/patch.log"): void.append("patch"); return
        if V.run(["cmake", "--build", D, "--target", "ggml-hip", "-j", str(os.cpu_count() or 16)], O + "/build_%s.log" % b): void.append("build " + b); return
        so = next(x for x in glob.glob(D + "/**/libggml-hip.so*", recursive=True) if not os.path.islink(x)); d = os.path.join(W, "bins", b); shutil.copytree(bins["r15"], d, symlinks=True); dst = d + "/libggml-hip.so"; os.path.lexists(dst) and os.remove(dst); shutil.copy(so, dst); bins[b] = d
        has = b"FA_FP16_SUM" in open(so, "rb").read(); log("built", b, "%.0f s" % (time.time() - t), "holds the fp32 sum:", has)
        if has != (b == "r15x"): void.append("%s: sum switch in the library: %s" % (b, has))


def chat(text):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": 2, "temperature": 0, "top_p": 1, "seed": 1}
    return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900))["timings"]


def start(bins, arm, r, trace=None):
    b = "r15" if arm in ("r15b", "r15w") else arm; pl = PL["r142" if b == "r142" else "r15"]; d = bins[b]; e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(pl["env"], LD_LIBRARY_PATH=d)
    if arm == "r15w": e["GGML_HIP_FA_WMMA_512"] = "1"
    if trace: e.update(GPU_CLR_PROFILE_OUTPUT=trace, GGML_CUDA_DISABLE_GRAPHS="1")
    lf = "%s/srv_%s_%s.log" % (O, arm, "prof" if trace else r); p = subprocess.Popen([d + "/llama-server"] + [P(x[1:]) if x[0] == "@" else x for x in pl["argv"]] + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e)
    try:
        for _ in range(600):
            if p.poll() is not None: raise RuntimeError("server exit %s" % p.poll())
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok": break
            except Exception: pass  # noqa: BLE001
            time.sleep(0.5)
        x, y, z = TX[r % len(TX)], TX[(r + 2) % len(TX)], TX[(r + 1) % len(TX)]; q = "\n\nReply with one word."; chat("The history of the printing press shows how a single technical change can reshape a society. Summarize this in one sentence.")
        T = [("pp32k", "Long reading %d: two chapters follow.\n\n" % r + y["d16k"] + "\n\n" + x["d16k"] + q), ("pp32k2", "Second long reading %d: two more chapters follow.\n\n" % r + z["d16k"] + "\n\n" + y["d16k"] + q)]
        for s, t in T[:1] if trace else [("pp8k", x["pp8k"] + q)] + T:
            m = chat(t); rows.append({"arm": arm, "round": r, "cell": s, "n": m["prompt_n"], "ms": m["prompt_ms"], "trace": bool(trace)}); log(arm, r, s, m["prompt_n"], "%.1f tok/s" % m["prompt_per_second"])
    except Exception as x:  # noqa: BLE001
        void.append("%s round %s: %r" % (arm, r, x)); log(traceback.format_exc()[-600:])
    p.terminate()
    try: p.wait(90)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
    t = open(lf, errors="replace").read(); cur = collections.defaultdict(list)
    for m in re.finditer(r"task (\d+) \| prompt processing, n_tokens =\s*(\d+), progress = [\d.]+, t =\s*([\d.]+) s", t): cur[m[1]].append((int(m[2]), float(m[3])))
    return [c for c in cur.values() if c and c[-1][0] > 20000]


def kern(tr):
    EV = re.compile(r'^\{"name":"(.*?)","ph":"X","pid":\d+,"tid":\d+,"ts":([\d.]+),"dur":([\d.]+)'); E = []; fs = glob.glob(tr[:-5] + "*")
    for l in open(max(fs, key=os.path.getsize), errors="replace") if fs else []:
        m = EV.match(l)
        if m: E.append((float(m[2]), float(m[3]) / 1000, re.sub(r"\(.*", "", re.sub(r"^\w+ (?=\w)", "", m[1].replace("(anonymous namespace)::", "").replace("(ggml_type)", "T").replace("static ", "")))[:130]))
    E.sort(); d = collections.defaultdict(lambda: [0, 0.0, []])
    for _, t, n in E: d[n][0] += 1; d[n][1] += t; "flash_attn" in n and t > 0.4 and d[n][2].append(round(t, 2))
    [os.remove(x) for x in fs]; return {k: [v[0], round(v[1], 1), v[2]] for k, v in d.items()}


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]
    with cf.ThreadPoolExecutor(5) as ex: R = list(ex.map(lambda f: V.fetch(f[0], P(f[1]), f[2]), F))
    [log(*x) for x in R]
    if not all(x[0] for x in R): void.append("download"); return
    bins = {}
    for b, f in (("r142", "a.tgz"), ("r15", "b.tgz")): d = os.path.join(W, "bins", b); tarfile.open(P(f)).extractall(d); bins[b] = d
    build(bins); arms = [a for a in ("r142", "r15", "r15x", "r15m", "r15w", "r15b") if a in bins or a in ("r15w", "r15b")]; C = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in range(3):
        for i in range(len(arms)):
            a = arms[(i + 2 * r) % len(arms)]
            for c in start(bins, a, r):
                for (n0, t0), (n1, t1) in zip([(0, 0)] + c, c):
                    if n1 - n0 == 2048: C[n1][a].append(t1 - t0)
        json.dump(rows, open(O + "/rows.json", "w"), indent=1)
    K = {}
    for a in [x for x in ("r142", "r15", "r15x", "r15m") if x in bins]:
        tr = "%s/trace_%s.json" % (W, a); start(bins, a, 0, tr)
        try: K[a] = kern(tr)
        except Exception: void.append("kernel table " + a); log(traceback.format_exc()[-600:])  # noqa: BLE001
    json.dump(K, open(O + "/kern.json", "w"))
    L = ["# Gemma-4-26B prompts on gfx1151 ROCm, b13171-mix-036ab38 against b13559-mix-1d48f73", "void: %s" % void, "", "## tok/s, median of 3 starts (min to max), against r142"]
    for s in ("pp8k", "pp32k", "pp32k2"):
        v = {a: [x["n"] / x["ms"] * 1000 for x in rows if x["arm"] == a and x["cell"] == s and not x["trace"]] for a in arms}
        L.append("- %s: " % s + "; ".join("%s %.1f (%.1f to %.1f) %+.1f%%" % (a, st.median(z), min(z), max(z), 100 * (st.median(z) / st.median(v["r142"]) - 1)) for a, z in v.items() if z and v["r142"]))
    L += ["", "## seconds per 2,048 tokens by depth", "| depth | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 1)] + ["| %d | " % n + " | ".join("%.3f" % st.median(C[n][a]) if C[n].get(a) else "-" for a in arms) + " |" for n in sorted(C) if len(C[n]) > 2]
    L += ["", "## kernel time of one 31K prompt, ms (calls)", "| kernel | " + " | ".join(K) + " |", "|" + "---|" * (len(K) + 1)]
    al = {k for v in K.values() for k in v}; f = lambda a, k: K[a].get(k, [0, 0.0])
    for k in sorted(al, key=lambda k: -max(f(a, k)[1] for a in K))[:28]: L.append("| %s | " % k + " | ".join("%.0f (%d)" % (f(a, k)[1], f(a, k)[0]) for a in K) + " |")
    L.append("| all | " + " | ".join("%.0f" % sum(x[1] for x in K[a].values()) for a in K) + " |")
    open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)


if __name__ == "__main__":
    try: main()
    finally:
        if not os.path.exists(O + "/SUMMARY.md"): open(O + "/SUMMARY.md", "w").write("void: %s\n" % (void or ["no result"]))
