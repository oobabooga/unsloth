#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""fix6.py: prompt attention on gfx1151 ROCm. The published b13656-mix-d67e382 package with libggml-hip.so rebuilt from the published source with the release's own ROCm nightly, no ccache:
x = the source as published, pin = with pin.patch (the one-bit selection mask of Qwen4 gets attention kernels of its own, all other kernels read only the usual mask), b59 = the published b13559-mix-1d48f73, the last one without the bit mask.
Per model: time of every kernel over one long prompt (two starts per arm), prompt speed at 8K and 32K and writing with the model's drafter, 256 tokens of new text and 256 after the 8K text (ROUNDS starts per arm), log probabilities of every token. Qwen4 also with its bit mask off (xnb).
Limits, fixed before the run: replies and log probabilities of pin equal x bit for bit; no attention kernel of pin more than 0.5% slower than x; writing not more than 1% slower than x; op tests, test-fattn-sum and test-qsa-bit-mask pass with both.
Worth its own card session (R9700) when the prompts of one model gain at least 0.5%. Public files only, sha256 checked, no token. Result: out/SUMMARY.md, rows.json, kern.json."""
import collections, concurrent.futures as cf, glob, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = V.log; DRY = os.environ.get("DRY")
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; A, B = "b13559-mix-1d48f73", "b13656-mix-d67e382"; PK = "app-%s-linux-x64-rocm-gfx1151.tar.gz"; HF = "https://huggingface.co/unsloth/"
F = [(REL % A + PK % A, "a.tgz", "5de7ebeff405a6fbc7d4d07875d333bb7756896a60d574fad8e7b215628d1d0f"), (REL % B + PK % B, "b.tgz", "e0e5afb80b05df52970c2e080f95197d1968491a727e238d0932f8cbdedd947b"),
     (REL % B + "llama.cpp-source-%s.tar.gz" % B, "s.tgz", "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a"),
     ("https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz", "rocm.tgz", None)]
M = {"q38": [("Qwen3.8-27B-GGUF/resolve/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/", "Qwen3.8-27B-UD-Q4_K_XL.gguf", "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211")],
     "ink": [("Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"), ("Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/", "dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0")],
     "g26": [("gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"), ("gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/", "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")],
     "q4": [("Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/", "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30"), ("Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/", "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")],
     "mg30": [("Muse-Glimmer-1.5-30B-GGUF/resolve/29b3d2c34632b7d5f2df1a915c00cba1657d00b2/", "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa"), ("Muse-Glimmer-1.5-30B-GGUF/resolve/29b3d2c34632b7d5f2df1a915c00cba1657d00b2/", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9")]}
MODELS = os.environ.get("MODELS", "q38,ink,q4,g26,mg30").split(","); ROUNDS = int(os.environ.get("ROUNDS", "2")); CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
void, bad, rows = [], [], []; PORT = 18461; PL = json.load(open(HERE + "/plans.json")); TX = json.load(open(HERE + "/prompts.json"))["rounds"]
P = lambda *x: os.path.join(W, "m", *x)
TESTS = ("test-backend-ops", "test-fattn-sum", "test-qsa-bit-mask")


def build(bins):
    R = os.path.join(W, "rocm"); os.makedirs(R); t = time.time()
    if V.run(["tar", "xzf", P("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    log("rocm unpacked %.0f s" % (time.time() - t)); os.environ.update(ROCM_PATH=R, HIP_PATH=R); S = os.path.join(W, "src"); tarfile.open(P("s.tgz")).extractall(S); S = os.path.join(S, os.listdir(S)[0]); C = R + "/lib/llvm/bin/clang"
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++"]
    D = os.path.join(W, "build"); H = {}
    for b in ("x", "pin"):
        t = time.time()
        if b == "pin" and V.run(["patch", "-p1", "-d", S, "-i", HERE + "/pin.patch"], O + "/patch.log"): void.append("patch"); return
        if not os.path.exists(D + "/build.ninja") and V.run(["cmake", "-S", S, "-B", D] + fl, O + "/cmake.log"): void.append("cmake " + b); return
        if V.run(["cmake", "--build", D, "--target", "ggml-hip", *TESTS, "-j", str(os.cpu_count() or 16)], O + "/build_%s.log" % b): void.append("build " + b); return
        so = next(x for x in glob.glob(D + "/**/libggml-hip.so*", recursive=True) if not os.path.islink(x)); d = os.path.join(W, "bins", b); shutil.copytree(bins["r15"], d, symlinks=True); dst = d + "/libggml-hip.so"; os.path.lexists(dst) and os.remove(dst); shutil.copy(so, dst)
        [shutil.copy(os.path.join(D, "bin", q), d) for q in TESTS]; z = open(so, "rb").read(); H[b] = hash(z); log("built", b, "%.0f s" % (time.time() - t), "release compiler:", CLANG in z); bins[b] = d
        if CLANG not in z: void.append(b + ": not the release compiler")
    if len(set(H.values())) != 2: void.append("both arms hold the same library")


def chat(text, n):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_p": 1, "seed": 1, "logprobs": True, "top_logprobs": 5}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800)); return dict(j["timings"], lp=[[y["token"], y["logprob"]] + [z["logprob"] for z in y["top_logprobs"]] for y in ((j["choices"][0].get("logprobs") or {}).get("content") or [])])


def start(bins, m, arm, r, trace=None):
    b = "x" if arm == "xnb" else arm; pl = PL[m]; d = bins[b]; e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(pl["env"], LD_LIBRARY_PATH=d)
    if arm == "xnb": e["LLAMA_QSA_BIT_MASK"] = "0"
    if trace: e.update(GPU_CLR_PROFILE_OUTPUT=trace, GGML_CUDA_DISABLE_GRAPHS="1")
    lf = "%s/srv_%s_%s_%s.log" % (O, m, arm, "prof%s" % r if trace else r); p = subprocess.Popen([d + "/llama-server"] + [P(x[1:]) if x[0] == "@" else x for x in pl["argv"]] + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e)
    try:
        for _ in range(900):
            if p.poll() is not None: raise RuntimeError("server exit %s: %s" % (p.poll(), open(lf, errors="replace").read()[-300:]))
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok": break
            except Exception: pass  # noqa: BLE001
            time.sleep(0.5)
        x, y = TX[r % len(TX)], TX[(r + 2) % len(TX)]; q = "\n\nRetell the end of this text in two sentences."; chat("The history of the printing press shows how a single technical change can reshape a society. Summarize this in one sentence.", 8)
        long = ("pp32k", "Long reading %d: two chapters follow.\n\n" % r + y["d16k"] + "\n\n" + x["d16k"] + q)
        for s, t in [("pp8k", x["pp8k"] + q)] if trace and m == "q4" else [long] if trace else [("new", "Write an original story of about 300 words about %s." % ("a lighthouse keeper who finds a map", "two rival bakers", "a chess club in a mountain town")[r % 3]), ("pp8k", x["pp8k"] + "\n\nRetell this text in your own words."), long]:
            c = chat(t, 4 if trace else 32 if s == "pp32k" else 256); rows.append({"m": m, "arm": arm, "round": r, "cell": s, "n": c["prompt_n"], "ms": c["prompt_ms"], "trace": bool(trace), "lp": c["lp"], "dn": c["predicted_n"], "da": c.get("draft_n_accepted") or 0, "dms": c["predicted_ms"]}); log(m, arm, r, s, c["prompt_n"], "%.1f tok/s, writes %.1f" % (c["prompt_per_second"], c["predicted_per_second"]))
    except Exception as x:  # noqa: BLE001
        void.append("%s %s round %s: %r" % (m, arm, r, x)); log(traceback.format_exc()[-900:])
    p.terminate()
    try: p.wait(90)
    except subprocess.TimeoutExpired: p.kill(); p.wait()


def kern(tr):
    EV = re.compile(r'^\{"name":"(.*?)","ph":"X","pid":\d+,"tid":\d+,"ts":([\d.]+),"dur":([\d.]+),"args":\{"queue_id"'); d = collections.defaultdict(lambda: [0, 0.0]); fs = glob.glob(tr[:-5] + "*")
    for l in open(max(fs, key=os.path.getsize), errors="replace") if fs else []:
        q = EV.match(l)
        if q: n = re.sub(r"\(.*", "", re.sub(r"^\w+ (?=\w)", "", q[1].replace("(anonymous namespace)::", "").replace("(ggml_type)", "T").replace("static ", "")))[:130]; d[n][0] += 1; d[n][1] += float(q[3]) / 1000
    [os.remove(x) for x in fs]; return {k: [v[0], round(v[1], 1)] for k, v in d.items()}


FA = lambda n: re.sub(r"^(flash_attn_ext_f16<\d+, \d+, \d+, \d+), (false|true), (false|true), (false|true)(, (false|true))?, T(\d+), T(\d+)(, (false|true))?>?.*", lambda q: q[1] + (", bias" if q[3] == "true" else "") + (", sparse" if q[6] == "true" else "") + (", BIT MASK" if q[10] == "true" else "") + ">", n)


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]
    dl = lambda f: V.fetch(f[0], P(f[1]), f[2]); ex = cf.ThreadPoolExecutor(4); fm = {m: [ex.submit(dl, (HF + u + n, n, s)) for u, n, s in M[m]] for m in MODELS}
    with cf.ThreadPoolExecutor(4) as e2: R = list(e2.map(dl, F))
    [log(*x) for x in R]
    if not all(x[0] for x in R): void.append("download"); return
    bins = {}
    for b, f in (("b59", "a.tgz"), ("r15", "b.tgz")): d = os.path.join(W, "bins", b); tarfile.open(P(f)).extractall(d); bins[b] = d
    if DRY: bins["x"] = bins["pin"] = bins["r15"]
    else: build(bins)
    L = ["# Prompt attention on gfx1151 ROCm: x = published b13656-mix-d67e382 rebuilt, pin = the same with pin.patch, b59 = published b13559-mix-1d48f73"]; T = ["", "## op tests"]; K = {}; S = ["", "## prompt speed, median of %d starts, and replies" % ROUNDS]
    if "x" not in bins or "pin" not in bins: L.append("void: %s" % void); open(O + "/SUMMARY.md", "w").write("\n".join(L)); return
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}
    for a in ("x", "pin"):
        for n, c in (("ops", ["test-backend-ops", "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT"]), ("sum", ["test-fattn-sum"]), ("bits", ["test-qsa-bit-mask"])):
            lf = "%s/op_%s_%s.log" % (O, a, n); rc = V.run([bins[a] + "/" + c[0]] + c[1:], lf, env=dict(e, LD_LIBRARY_PATH=bins[a] + ":" + os.path.join(W, "build", "bin")), timeout=1800); t = open(lf, errors="replace").read(); T.append("- %s %s: rc %d, %s" % (a, n, rc, (re.findall(r"\d+/\d+ tests passed|\d+ checked, \d+ failed|\d+ compared, \d+ failed, \d+ skipped", t) or ["no count"])[-1])); log(T[-1])
            if n == "bits": us = [(int(q[1]), int(q[2])) for q in re.finditer(r"mask (\d+) us  bits (\d+) us", t)]; T.append("  - bit mask kernels together %d us, usual mask %d us" % (sum(u[1] for u in us), sum(u[0] for u in us)))
            if rc: bad.append("%s %s rc %d" % (a, n, rc))
    for m in MODELS:
        for f in fm[m]: log(*f.result())
        if not all(f.result()[0] for f in fm[m]): void.append("download " + m); continue
        ks = K.setdefault(m, {})
        for r in range(2):
            for a in (("b59", "x", "pin") + (("xnb",) if m == "q4" else ()))[::1 if r == 0 else -1]:
                tr = "%s/trace_%s_%s%d.json" % (W, m, a, r); start(bins, m, a, 0, tr)
                try: ks.setdefault(a, []).append(kern(tr))
                except Exception: void.append("kernel table %s %s" % (m, a)); log(traceback.format_exc()[-600:])  # noqa: BLE001
        for r in range(ROUNDS):
            for a in (("b59", "x", "pin") + (("xnb",) if m == "q4" else ()))[::1 if r % 2 == 0 else -1]: start(bins, m, a, r)
        json.dump(rows, open(O + "/rows.json", "w")); json.dump(K, open(O + "/kern.json", "w"))
        for s in ("pp8k", "pp32k"):
            v = {a: [z["n"] / z["ms"] * 1000 for z in rows if z["m"] == m and z["arm"] == a and z["cell"] == s and not z["trace"]] for a in ("b59", "x", "pin", "xnb")}
            if v["x"] and v["pin"]: S.append("- %s %s: " % (m, s) + "; ".join("%s %.1f (%.1f to %.1f) %+.2f%%" % (a, st.median(z), min(z), max(z), 100 * (st.median(z) / st.median(v["x"]) - 1)) for a, z in v.items() if z))
        for s, nm in (("new", "new text"), ("pp8k", "after 8K")):
            v = {a: [z["dms"] / max(1, z["dn"] - z["da"]) for z in rows if z["m"] == m and z["arm"] == a and z["cell"] == s and not z["trace"]] for a in ("b59", "x", "pin", "xnb")}
            if v["x"] and v["pin"]:
                g = st.median(v["pin"]) / st.median(v["x"]); S.append("- %s writing, %s, ms per step: " % (m, nm) + "; ".join("%s %.3f (%.3f to %.3f)" % (a, st.median(z), min(z), max(z)) for a, z in v.items() if z) + "; pin / x %.4f" % g)
                if g > 1.01: bad.append("%s writing %s %.3f" % (m, nm, g))
        Q = {(z["cell"], z["round"], z["arm"]): z["lp"] for z in rows if z["m"] == m and not z["trace"]}; q = [k for k in Q if k[2] == "x"]; same = sum(Q[k] == Q.get(k[:2] + ("pin",)) for k in q); tok = sum(len(Q[k]) for k in q); S.append("- %s: replies and log probabilities of pin equal x: %d of %d requests, %d tokens" % (m, same, len(q), tok))
        if same != len(q) or not tok: bad.append("%s: replies %d of %d" % (m, same, len(q)))
        [os.remove(P(n)) for _, n, _ in M[m] if os.path.exists(P(n))]
    N = ["", "## kernel time of one prompt (32K, Qwen4 8K), ms, two starts"]
    for m, ks in K.items():
        f = lambda a, k: [sum(v[1] for n, v in w.items() if FA(n) == k) for w in ks.get(a, [])]; al = {FA(n) for a in ks for w in ks[a] for n in w}; arms = list(ks); tot = {a: [sum(v[1] for n, v in w.items() if not n.startswith(("0x", "hip"))) for w in ks[a]] for a in arms}
        N += ["", "### " + m, "| kernel | " + " | ".join(arms) + " | pin / x |", "|" + "---|" * (len(arms) + 2)]
        for k in sorted((k for k in al if "flash_attn" in k or "fa256" in k), key=lambda k: -max(max(f(a, k) or [0]) for a in arms))[:9]:
            x, p = st.mean(f("x", k) or [0]), st.mean(f("pin", k) or [0]); N.append("| %s | " % k + " | ".join(" / ".join("%.0f" % z for z in f(a, k)) for a in arms) + " | %s |" % ("%.3f" % (p / x) if x else "-"))
            if x > 100 and p / x > 1.005: bad.append("%s: %s %.3f" % (m, k, p / x))
        N.append("| all kernels | " + " | ".join(" / ".join("%.0f" % z for z in tot[a]) for a in arms) + " | %.4f |" % (st.mean(tot["pin"] or [0]) / max(1, st.mean(tot["x"] or [1]))))
    if not DRY: V.run(["bash", "-c", "xz -T0 -3 -c %s/libggml-hip.so > %s/libggml-hip_gfx1151_625.so.xz" % (bins["pin"], O)], O + "/xz.log")
    L += ["void: %s" % void, "limits missed: %s" % bad] + S + N + T; open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)


if __name__ == "__main__":
    try: main()
    finally:
        if not os.path.exists(O + "/SUMMARY.md"): open(O + "/SUMMARY.md", "w").write("void: %s\n" % (void or ["no result"]))
