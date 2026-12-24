#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""steps635.py WORK k|p: prompt attention of Inkling 2 (and Gemma-4-26B) on gfx1151 ROCm, one step at a time. Published source b13656-mix-d67e382 built twice with the release's own ROCm nightly, no ccache:
x = as published, pin = with pin.patch. Arms (all but x on pin):
  off  no switch
  a    GGML_HIP_FA_SKIP_MASKED=1: today's kernel skips K/V tiles that all of its queries mask out
  g    a + GGML_HIP_FA_GROUP_INDEXED=1: control, today's kernel with 3 heads per block and the indexed bias
  b    GGML_HIP_FA_128_BANDED=1: new kernel, bias by distance, one head x 128 queries per block (skips tiles by itself)
  c    b + GGML_HIP_FA_128_GROUP=1: three heads x 42 queries per block
Part k: error of the attention against fp64 for every arm, op tests, kernel times of an 8K and a 32K prompt. No prompt speeds: the forecast is written from these times first.
Part p: whole prompts, writing, drafts, KLD against the CPU; the window test for x, off and a again (part k had the skip from 256 tokens on, p from 17).
Limits, fixed before the run:
  off   bits equal x in every case of test-flash-attn-window (k) and replies and log probabilities equal x (p)
  a     bits equal off in every case of the window test; replies equal x
  g b c error against fp64 not above that of off in any case with a relative bias
  p     8K and 32K prompts of a, b, c faster than x by more than the spread; writing not more than 1% slower; KLD of b and c not above x + the larger of 10% of x and |x at 1,024 - x at 512|
Public files only, sha256 checked, no token. Result: out/SUMMARY.md, rows.json, kern.json, window.json."""
import collections, concurrent.futures as cf, glob, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); PART = sys.argv[2]; O = V.OUT = os.path.join(W, "out"); log = V.log; DRY = os.environ.get("DRY")
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; B = "b13656-mix-d67e382"
F = [(REL % B + "app-%s-linux-x64-rocm-gfx1151.tar.gz" % B, "b.tgz", "e0e5afb80b05df52970c2e080f95197d1968491a727e238d0932f8cbdedd947b"), (REL % B + "llama.cpp-source-%s.tar.gz" % B, "s.tgz", "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a"),
     ("https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz", "rocm.tgz", None)]
ROUNDS = int(os.environ.get("ROUNDS", "3")); CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
void, bad, rows, S = [], [], [], []; PORT = 18463; PL = json.load(open(HERE + "/plans.json")); TX = json.load(open(HERE + "/prompts.json"))["rounds"]
P = lambda *x: os.path.join(W, "m", *x)
A1 = {"GGML_HIP_FA_SKIP_MASKED": "1"}; B1 = {"GGML_HIP_FA_128_BANDED": "1"}
ENV = {"x": {}, "off": {}, "a": A1, "g": dict(A1, GGML_HIP_FA_GROUP_INDEXED="1"), "b": B1, "c": dict(B1, GGML_HIP_FA_128_GROUP="1")}; LIB = {k: "x" if k == "x" else "pin" for k in ENV}
MA, MB, MC = "GGML_HIP_FA_SKIP_MASKED=1: prompt attention skips", "relative bias, 1 heads per block", "relative bias, 3 heads per block"
MARK = {"x": (0, 0, 0), "off": (0, 0, 0), "a": (1, 0, 0), "g": (1, 0, 0), "b": (0, 1, 0), "c": (0, 0, 1)}  # which log lines an arm must have
TARGETS = ["ggml-hip", "llama-server", "llama-perplexity", "test-backend-ops"]
marks = lambda t: tuple(int(m in t) for m in (MA, MB, MC))


def env(bins, arm, model="ink", **kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(PL[model]["env"], **ENV[arm]); e.update(kw, LD_LIBRARY_PATH=bins[LIB[arm]] + ":" + bins["rel"]); return e


def build(bins):
    R = os.path.join(W, "rocm"); os.makedirs(R); t = time.time()
    if V.run(["tar", "xzf", P("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    os.environ.update(ROCM_PATH=R, HIP_PATH=R); D0 = os.path.join(W, "src"); tarfile.open(P("s.tgz")).extractall(D0); D0 = os.path.join(D0, os.listdir(D0)[0]); C = R + "/lib/llvm/bin/clang"
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++"]
    D = os.path.join(W, "build"); H = {}
    for b in ("x", "pin"):
        t = time.time()
        if b == "pin" and V.run(["patch", "-p1", "-d", D0, "-i", HERE + "/pin.patch"], O + "/patch.log"): void.append("patch"); return
        if V.run(["cmake", "-S", D0, "-B", D] + fl, O + "/cmake_%s.log" % b): void.append("cmake " + b); return   # again for pin: the patch adds a file, the sources are a glob
        if V.run(["cmake", "--build", D, "--target", *TARGETS, *(["test-flash-attn-window"] if b == "pin" else []), "-j", str(os.cpu_count() or 16)], O + "/build_%s.log" % b): void.append("build " + b); return
        d = os.path.join(W, "bins", b); shutil.copytree(D + "/bin", d, symlinks=True); so = os.path.realpath(d + "/libggml-hip.so"); z = open(so, "rb").read(); H[b] = hash(z); bins[b] = d
        log("built", b, "%.0f s" % (time.time() - t), "release compiler:", CLANG in z, "library %.1f MiB" % (len(z) / 2**20)); S.append("- library %s: %.1f MiB" % (b, len(z) / 2**20))
        if CLANG not in z: void.append(b + ": not the release compiler")
    if len(set(H.values())) != 2: void.append("both arms hold the same library")
    if PART == "k" and V.run(["bash", "-c", "xz -T0 -3 -c %s > %s/libggml-hip_gfx1151_steps.so.xz" % (os.path.realpath(bins["pin"] + "/libggml-hip.so"), O)], O + "/xz.log"): log("library not kept")


def window(bins, arms=tuple(ENV)):
    R = {}; exe = bins["pin"] + "/test-flash-attn-window"
    for a in arms:
        lf = "%s/window_%s.log" % (O, a); rc = V.run([exe, "--device", "ROCm0"], lf, env=env(bins, a), timeout=1500); t = open(lf, errors="replace").read()
        R[a] = {m[0].strip(): (float(m[1]), float(m[2]), m[3]) for m in re.findall(r"ROCm0: (.+?)\s+error ([\d.e+-]+|inf), worst query and head ([\d.e+-]+|inf), bits (\w+)", t)}; mk = marks(t); log("window test", a, "rc", rc, len(R[a]), "cases, marks", mk)
        if mk != MARK[a]: void.append("window test %s: marks %s" % (a, mk))
        if rc: bad.append("window test %s rc %d" % (a, rc))
    json.dump(R, open(O + "/window.json", "w")); L = ["", "## error of the attention against fp64 (rms relative to the result; = : bits equal x)", "| case | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 1)]
    for n in R["x"]:
        L.append("| %s | " % n + " | ".join("%.2e%s" % (R[a][n][0], " =" if a != "x" and R[a][n][2] == R["x"][n][2] else "") if n in R[a] else "-" for a in arms) + " |")
        if R["off"].get(n, [0, 0, 1])[2] != R["x"][n][2]: bad.append("off differs from x: " + n)
        if R["a"].get(n, [0, 0, 1])[2] != R["off"].get(n, [0, 0, 2])[2]: bad.append("a differs from off: " + n)
    if len(R["x"]) != 19: void.append("window test: %d of 19 cases" % len(R["x"]))
    if "g" not in arms: return L
    today = {"banded: window ring, one chat": "window ring of 4 slots, one chat", "banded: window ring, wrapped": "window ring of 4 slots, wrapped", "banded: all cells of a chat, 8K": "all cells of a chat, 8K", "banded: all cells of a chat, 32K": "all cells of a chat, 32K", "banded: all cells of one of 2 chats": "all cells of one of 2 chats"}
    for n, o in today.items():  # the same sums: today's prompts take the indexed form, the new kernel the banded one
        for a in ("b", "c"):
            if R[a].get(n, [9])[0] > R["off"].get(o, [0])[0]: bad.append("error of %s above today's: %s" % (a, n))
    for n in today.values():
        if R["g"].get(n, [9])[0] > R["off"].get(n, [0])[0]: S.append("- control g has a larger error than today: " + n)
    return L


def chat(text, n):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_p": 1, "seed": 1, "logprobs": True, "top_logprobs": 5}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800)); return dict(j["timings"], lp=[[y["token"], y["logprob"]] + [z["logprob"] for z in y["top_logprobs"]] for y in ((j["choices"][0].get("logprobs") or {}).get("content") or [])], text=j["choices"][0]["message"].get("content") or "")


def start(bins, model, arm, r, cells, trace=None):
    e = env(bins, arm, model); L = PL[model]
    if trace: e.update(GPU_CLR_PROFILE_OUTPUT=trace, GGML_CUDA_DISABLE_GRAPHS="1")
    lf = "%s/srv_%s_%s_%s.log" % (O, model, arm, "prof_" + cells[0] if trace else r); p = subprocess.Popen([bins[LIB[arm]] + "/llama-server"] + [P(x[1:]) if x[0] == "@" else x for x in L["argv"]] + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e)
    try:
        for _ in range(900):
            if p.poll() is not None: raise RuntimeError("server exit %s: %s" % (p.poll(), open(lf, errors="replace").read()[-300:]))
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok": break
            except Exception: pass  # noqa: BLE001
            time.sleep(0.5)
        x, y = TX[r % len(TX)], TX[(r + 2) % len(TX)]; q = "\n\nRetell the end of this text in two sentences."; chat("The history of the printing press shows how a single technical change can reshape a society. Summarize this in one sentence.", 8)
        T = {"new": "Write an original story of about 300 words about %s." % ("a lighthouse keeper who finds a map", "two rival bakers", "a chess club in a mountain town")[r % 3], "pp8k": x["pp8k"] + "\n\nRetell this text in your own words.", "pp32k": "Long reading %d: two chapters follow.\n\n" % r + y["d16k"] + "\n\n" + x["d16k"] + q}
        for s in cells:
            c = chat(T[s], 4 if trace else 256); rows.append({"model": model, "arm": arm, "round": r, "cell": s, "n": c["prompt_n"], "ms": None if trace else c["prompt_ms"], "trace": bool(trace), "lp": c["lp"], "dn": c["predicted_n"], "da": c.get("draft_n_accepted") or 0, "dd": c.get("draft_n") or 0, "dms": c["predicted_ms"], "text": c["text"]})
            log(model, arm, r, s, c["prompt_n"], "tokens" if trace else "%.1f tok/s, writes %.1f" % (c["prompt_per_second"], c["predicted_per_second"]))
        t = open(lf, errors="replace").read(); mk = marks(t); want = MARK[arm]
        if mk != want: void.append("%s %s round %s: marks %s" % (model, arm, r, mk))
        if not trace and r == 0: S.append("- %s %s: %s" % (model, arm, "; ".join(re.sub(r"\s+", " ", m.strip()) for m in re.findall(r"sched_reserve:\s+(\S+ compute buffer size =\s+[\d.]+ MiB)", t)[:2])))
    except Exception as x:  # noqa: BLE001
        void.append("%s %s round %s: %r" % (model, arm, r, x)); log(traceback.format_exc()[-900:])
    p.terminate()
    try: p.wait(90)
    except subprocess.TimeoutExpired: p.kill(); p.wait()


def kern(tr):
    EV = re.compile(r'^\{"name":"(.*?)","ph":"X","pid":\d+,"tid":\d+,"ts":([\d.]+),"dur":([\d.]+),"args":\{"queue_id"'); d = collections.defaultdict(lambda: [0, 0.0]); fs = glob.glob(tr[:-5] + "*"); lo, hi = 1e30, 0
    for l in open(max(fs, key=os.path.getsize), errors="replace") if fs else []:
        q = EV.match(l)
        if q: n = re.sub(r"\(.*", "", re.sub(r"^\w+ (?=\w)", "", q[1].replace("(anonymous namespace)::", "").replace("(ggml_type)", "T").replace("static ", "")))[:130]; d[n][0] += 1; d[n][1] += float(q[3]) / 1000
    [os.remove(x) for x in fs]; return {k: [v[0], round(v[1], 1)] for k, v in d.items()}


def part_k(bins):
    X = window(bins); write(X); X += ["", "## op tests"]
    for a, op in (("off", "FLASH_ATTN_EXT"), ("a", "FLASH_ATTN_EXT"), ("b", "FLASH_ATTN_EXT_BANDED"), ("c", "FLASH_ATTN_EXT_BANDED")):
        lf = "%s/op_%s.log" % (O, a); rc = V.run([bins["pin"] + "/test-backend-ops", "test", "-b", "ROCm0", "-o", op], lf, env=env(bins, a), timeout=2400); t = open(lf, errors="replace").read(); X.append("- %s %s: rc %d, %s" % (a, op, rc, (re.findall(r"\d+/\d+ tests passed", t) or ["no count"])[-1])); log(X[-1])
        if rc: bad.append("op tests " + a); X += ["  - " + re.sub(r"\x1b\[[0-9;]*m", "", l)[:300] for l in t.splitlines() if "FAIL" in l][:12]
    write(X); return X


def times(bins, X):
    K = {}
    for model, arms in (("ink", ("off", "a", "g", "b", "c")), ("g26", ("off", "a"))):
        for s, rr in (("pp8k", 2), ("pp32k", 2)):
            for r in range(rr):
                for a in arms[::1 if r == 0 else -1]:
                    tr = "%s/trace_%s_%s_%s%d.json" % (W, model, a, s, r); start(bins, model, a, 0, [s], tr)
                    try: K.setdefault(model + " " + s, {}).setdefault(a, []).append(kern(tr))
                    except Exception: void.append("kernel table %s" % a); log(traceback.format_exc()[-600:])  # noqa: BLE001
                    json.dump(K, open(O + "/kern.json", "w"))
    skip = lambda n: n.startswith(("0x", "hip", "H2D", "D2H"))
    for s, ks in K.items():
        al = {n for a in ks for w in ks[a] for n in w if not skip(n)}; g = lambda a, n: st.mean([w.get(n, [0, 0])[1] for w in ks[a]]); c = lambda a, n: ks[a][0].get(n, [0, 0])[0]; fa = {n for n in al if n.startswith(("flash_attn", "fa128", "fattn"))}; nt = {(z["n"]) for z in rows if z["trace"] and z["model"] + " " + z["cell"] == s}
        X += ["", "## kernel time, %s, %s tokens, ms (launches)" % (s, sorted(nt)), "| kernel | " + " | ".join(ks) + " |", "|" + "---|" * (len(ks) + 1)]
        for nm, z in (("all kernels", al), ("attention", fa)): X.append("| **%s** | " % nm + " | ".join("%.0f (%.0f to %.0f)" % (sum(g(a, n) for n in z), min(sum(w.get(n, [0, 0])[1] for n in z) for w in ks[a]), max(sum(w.get(n, [0, 0])[1] for n in z) for w in ks[a])) for a in ks) + " |")
        for n in sorted(al, key=lambda n: -max(g(a, n) for a in ks))[:24]: X.append("| %s | " % n + " | ".join("%.1f (%d)" % (g(a, n), c(a, n)) for a in ks) + " |")
    write(X); return X


def kld(bins):
    tf = os.path.join(W, "kld.txt"); open(tf, "w").write("\n\n".join(t["d16k"] for t in TX)); M = P("Inkling-2-Mini-UD-Q4_K_XL.gguf"); L = []
    for c, n in ((8192, 2), (32768, 1)):
        base = os.path.join(W, "base%d.bin" % c); t = time.time(); com = ["-m", M, "-f", tf, "-c", str(c), "--chunks", str(n), "--kl-divergence-base", base, "--flash-attn", "on", "--threads", "16", "--verbosity", "4"]; exe = bins["x"] + "/llama-perplexity"
        rc = V.run([exe] + com + ["-ngl", "0", "--device", "none", "-b", "1024", "-ub", "512"], O + "/kld_base%d.log" % c, env=env(bins, "x"), timeout=3000); log("CPU reference", c, "rc", rc, "%.0f s" % (time.time() - t))
        if rc or not os.path.exists(base): void.append("KLD reference %d" % c); continue
        K = {}
        for a, ub in (("x", 1024), ("x", 512), ("a", 1024), ("b", 1024), ("c", 1024), ("c", 512)):
            lf = O + "/kld_%s_%d_%d.log" % (a, ub, c); rc = V.run([bins[LIB[a]] + "/llama-perplexity"] + com + ["--kl-divergence", "-ngl", "99", "--fit", "off", "-b", "1024", "-ub", str(ub)], lf, env=env(bins, a), timeout=1200); t = open(lf, errors="replace").read()
            m = re.findall(r"Mean\s+KLD:\s+([-\d.]+)", t); top = re.findall(r"Same top:\s+([\d.]+)", t); mx = re.findall(r"Maximum KLD:\s+([-\d.]+)", t)
            if rc or not m: void.append("KLD %s %d %d rc %s" % (a, ub, c, rc)); continue
            if marks(t)[1:] != MARK[a][1:]: void.append("KLD %s %d: marks %s" % (a, c, marks(t)))
            K[(a, ub)] = float(m[-1]); L.append("| %d x %d | %s | %d | %s | %s | %s |" % (n, c, a, ub, m[-1], (mx or ["-"])[-1], (top or ["-"])[-1]))
        os.remove(base)
        if ("x", 1024) in K and ("x", 512) in K:
            lim = K[("x", 1024)] + max(0.1 * K[("x", 1024)], abs(K[("x", 1024)] - K[("x", 512)])); L.append("| %d x %d | limit at 1,024 | | %.6f | | |" % (n, c, lim))
            bad.extend("KLD of %s at %d" % (a, c) for a in ("a", "b", "c") if K.get((a, 1024), 9) > lim)
    return ["", "## KLD against the CPU on the same file, second half of each context", "| contexts | arm | micro-batch | mean KLD | largest | same top token |", "|---|---|---|---|---|---|"] + L


def part_p(bins, X):
    tp = lambda z: z["n"] / z["ms"] * 1000; step = lambda z: z["dms"] / max(1, z["dn"] - z["da"])
    for r in range(ROUNDS):
        for model, arms in (("ink", ("x", "off", "a", "b", "c")), ("g26", ("x", "a"))):
            for a in arms[r % len(arms):] + arms[:r % len(arms)]: start(bins, model, a, r, ["new", "pp8k", "pp32k"])
        json.dump(rows, open(O + "/rows.json", "w"))
    for model, arms in (("ink", ("x", "off", "a", "b", "c")), ("g26", ("x", "a"))):
        X += ["", "## %s: prompts (tok/s) and writing (ms per step), median of %d starts" % (model, ROUNDS), "| cell | " + " | ".join(arms) + " | " + " | ".join(a + " / x" for a in arms[1:]) + " |", "|" + "---|" * (2 * len(arms))]; N = [z for z in rows if z["model"] == model and not z["trace"]]
        for s, nm, f in (("pp8k", "8K prompt", tp), ("pp32k", "32K prompt", tp), ("new", "writing, new text", step), ("pp8k", "writing after 8K", step), ("pp32k", "writing after 32K", step), ("new", "accepted drafts, new text", lambda z: z["da"] / max(1, z["dd"])), ("pp32k", "accepted drafts after 32K", lambda z: z["da"] / max(1, z["dd"]))):
            v = {a: [f(z) for z in N if z["arm"] == a and z["cell"] == s] for a in arms}
            if not all(v.values()): void.append("%s cell %s" % (model, nm)); continue
            m = {a: st.median(z) for a, z in v.items()}; X.append("| %s | " % nm + " | ".join("%.3g (%.3g to %.3g)" % (m[a], min(v[a]), max(v[a])) if "draft" in nm else "%.1f (%.1f to %.1f)" % (m[a], min(v[a]), max(v[a])) for a in arms) + " | " + " | ".join("%.3f" % (m[a] / max(m["x"], 1e-9)) for a in arms[1:]) + " |")
            for a in arms[1:]:
                if "prompt" in nm and a != "off" and min(v[a]) <= max(v["x"]): bad.append("%s %s of %s not outside the spread" % (model, nm, a))
                if nm.startswith("writing") and m[a] / m["x"] > 1.01: bad.append("%s %s of %s %.3f" % (model, nm, a, m[a] / m["x"]))
        Q = {(z["cell"], z["round"], z["arm"]): z["lp"] for z in N}; k = [z for z in Q if z[2] == "x"]; same = {a: sum(Q[z] == Q.get(z[:2] + (a,)) for z in k) for a in arms[1:]}; X.append("- replies and log probabilities equal x: " + ", ".join("%s %d" % z for z in same.items()) + " of %d requests" % len(k))
        for a in ("off", "a"):
            if a in same and same[a] != len(k): bad.append("%s: %s differs from x" % (model, a))
    write(X); X += [] if DRY == "nokld" else kld(bins); write(X)


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]
    dl = lambda f: V.fetch(f[0], P(f[1]), f[2]); ex = cf.ThreadPoolExecutor(2); fm = [ex.submit(dl, (u + n, n, s)) for u, n, s in json.load(open(HERE + "/files.json"))]
    with cf.ThreadPoolExecutor(3) as e2: R = list(e2.map(dl, F))
    [log(*x) for x in R]
    if not all(x[0] for x in R): void.append("download"); return
    d = os.path.join(W, "bins", "rel"); tarfile.open(P("b.tgz")).extractall(d); bins = {"rel": d}; build(bins)
    if "pin" not in bins: return
    X = part_k(bins) if PART == "k" else window(bins, ("x", "off", "a"))   # p: again, the steps of 17 to 255 tokens came in after part k
    for f in fm: log(*f.result())
    if not all(f.result()[0] for f in fm): void.append("model download"); return
    times(bins, X) if PART == "k" else part_p(bins, X)


def write(x):
    L = ["# Attention of Inkling 2 prompts step by step on gfx1151 ROCm, part %s: x = published b13656-mix-d67e382 rebuilt, others = with pin.patch" % PART, "void: %s" % void, "limits missed: %s" % bad, "", "## build and buffers"] + S + x; open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    try: main()
    finally:
        if not os.path.exists(O + "/SUMMARY.md"): write([])
        else: L = open(O + "/SUMMARY.md").read().split("\n"); L[1:3] = ["void: %s" % void, "limits missed: %s" % bad]; open(O + "/SUMMARY.md", "w").write("\n".join(L))
        print(open(O + "/SUMMARY.md").read(), flush=True)
