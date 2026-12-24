#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run636.py: prompts of Inkling 2 on gfx1151 ROCm with GGML_HIP_FA_128_BANDED and the fused expert block. One published source (b13656-mix-d67e382) built twice with the release's own ROCm nightly, no ccache: x = as published, pin = with pin.patch.
Arms: x; off = pin without a switch; on = pin with GGML_HIP_FA_128_BANDED=1 (row 635); moe = on with GGML_HIP_MOE_FFN_WMMA=1 and GGML_HIP_PROMPT_GFX11=1 (row 636); all = moe with GGML_HIP_MM_F32_WMMA=1, the existing fp16 kernel for fp32 matrices (router, loop control), first time on RDNA3.
Limits, fixed before the run:
  off   replies and log probabilities equal x bit for bit in every request
  ops   every MOE_FFN_SITU, MUL_MAT_ID and FLASH_ATTN_EXT_BANDED case passes with the switches on, and the new kernels ran in them
  speed moe against on, median of ROUNDS starts: 8K and 32K prompts at least 1.05x; writing (ms per step, new text and after 8K) not more than 1% slower than x
  KLD   against the CPU on the same file: mean of moe not above that of x + the larger of 10% of x and the distance between x at micro-batch 1,024 and 512
Public files only, sha256 checked, no token. Result: out/SUMMARY.md, rows.json, kern.json."""
import collections, concurrent.futures as cf, glob, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = V.log; DRY = os.environ.get("DRY")
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; B = "b13656-mix-d67e382"; HF = "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/"
F = [(REL % B + "app-%s-linux-x64-rocm-gfx1151.tar.gz" % B, "b.tgz", "e0e5afb80b05df52970c2e080f95197d1968491a727e238d0932f8cbdedd947b"), (REL % B + "llama.cpp-source-%s.tar.gz" % B, "s.tgz", "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a"),
     ("https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz", "rocm.tgz", None)]
ROUNDS = int(os.environ.get("ROUNDS", "3")); CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"; NEW = "grouped head-128 prompt attention"; MOE = "fused fp16 expert kernels on"
void, bad, rows, S = [], [], [], []; PORT = 18463; PL = json.load(open(HERE + "/plans.json"))["ink"]; TX = json.load(open(HERE + "/prompts.json"))["rounds"]
P = lambda *x: os.path.join(W, "m", *x)
ENV = {"x": {}, "off": {}, "on": {"GGML_HIP_FA_128_BANDED": "1"}, "moe": {"GGML_HIP_FA_128_BANDED": "1", "GGML_HIP_MOE_FFN_WMMA": "1", "GGML_HIP_PROMPT_GFX11": "1"}, "all": {"GGML_HIP_FA_128_BANDED": "1", "GGML_HIP_MOE_FFN_WMMA": "1", "GGML_HIP_PROMPT_GFX11": "1", "GGML_HIP_MM_F32_WMMA": "1"}}; LIB = {"x": "x", "off": "pin", "on": "pin", "moe": "pin", "all": "pin"}
TARGETS = ("ggml-hip", "llama-server", "llama-perplexity", "test-backend-ops")
GGUF = json.load(open(HERE + "/files.json"))


def env(bins, arm, **kw):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(PL["env"], **ENV[arm]); e.update(kw, LD_LIBRARY_PATH=bins[LIB[arm]] + ":" + bins["rel"]); return e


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
        if V.run(["cmake", "--build", D, "--target", *TARGETS, "-j", str(os.cpu_count() or 16)], O + "/build_%s.log" % b): void.append("build " + b); return
        d = os.path.join(W, "bins", b); shutil.copytree(D + "/bin", d, symlinks=True); so = os.path.realpath(d + "/libggml-hip.so"); z = open(so, "rb").read(); H[b] = hash(z); bins[b] = d
        log("built", b, "%.0f s" % (time.time() - t), "release compiler:", CLANG in z)
        if CLANG not in z: void.append(b + ": not the release compiler")
    if len(set(H.values())) != 2: void.append("both arms hold the same library")
    if V.run(["bash", "-c", "%s/lib/llvm/bin/llvm-readelf --version; xz -T0 -3 -c %s > %s/libggml-hip_gfx1151_636.so.xz; xz -T0 -3 -c %s > %s/libllama_636.so.xz" % (R, os.path.realpath(bins["pin"] + "/libggml-hip.so"), O, os.path.realpath(bins["pin"] + "/libllama.so"), O)], O + "/xz.log"): log("libraries not kept")


def chat(text, n):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_p": 1, "seed": 1, "logprobs": True, "top_logprobs": 5}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=1800)); return dict(j["timings"], lp=[[y["token"], y["logprob"]] + [z["logprob"] for z in y["top_logprobs"]] for y in ((j["choices"][0].get("logprobs") or {}).get("content") or [])], text=j["choices"][0]["message"].get("content") or "")


def start(bins, arm, r, cells, trace=None):
    e = env(bins, arm)
    if trace: e.update(GPU_CLR_PROFILE_OUTPUT=trace, GGML_CUDA_DISABLE_GRAPHS="1")
    lf = "%s/srv_%s_%s.log" % (O, arm, "prof_" + cells[0] if trace else r); p = subprocess.Popen([bins[LIB[arm]] + "/llama-server"] + [P(x[1:]) if x[0] == "@" else x for x in PL["argv"]] + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e)
    try:
        for _ in range(900):
            if p.poll() is not None: raise RuntimeError("server exit %s: %s" % (p.poll(), open(lf, errors="replace").read()[-300:]))
            try:
                if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=3)).get("status") == "ok": break
            except Exception: pass  # noqa: BLE001
            time.sleep(0.5)
        x, y = TX[r % len(TX)], TX[(r + 2) % len(TX)]; q = "\n\nRetell the end of this text in two sentences."; chat("The history of the printing press shows how a single technical change can reshape a society. Summarize this in one sentence.", 8)
        T = {"new": "Write an original story of about 300 words about %s." % ("a lighthouse keeper who finds a map", "two rival bakers", "a chess club in a mountain town")[r % 3], "pp8k": x["pp8k"] + "\n\nRetell this text in your own words.", "pp32k": "Long reading %d: two chapters follow.\n\n" % r + y["d16k"] + "\n\n" + x["d16k"] + q, "turn2": "And now in one sentence."}
        for s in cells:
            c = chat(T[s], 4 if trace else 64 if s == "pp32k" else 256); rows.append({"arm": arm, "round": r, "cell": s, "n": c["prompt_n"], "ms": c["prompt_ms"], "trace": bool(trace), "lp": c["lp"], "dn": c["predicted_n"], "da": c.get("draft_n_accepted") or 0, "dms": c["predicted_ms"], "text": c["text"]}); log(arm, r, s, c["prompt_n"], "%.1f tok/s, writes %.1f" % (c["prompt_per_second"], c["predicted_per_second"]))
        t = open(lf, errors="replace").read(); n = t.count(NEW)
        if (n > 0) != (arm in ("on", "moe", "all")) or (MOE in t) != (arm in ("moe", "all")): void.append("%s round %s: %d lines of the attention kernel, experts %s" % (arm, r, n, MOE in t))
        if not trace and r == 0: S.append("- %s: %s; new kernel up to launch %s" % (arm, "; ".join(re.sub(r"\s+", " ", m.strip()) for m in re.findall(r"sched_reserve:\s+(\S+ compute buffer size =\s+[\d.]+ MiB)", t)[:2]), (re.findall(re.escape(NEW) + r".*launch (\d+)", t) or ["0"])[-1]))
    except Exception as x:  # noqa: BLE001
        void.append("%s round %s: %r" % (arm, r, x)); log(traceback.format_exc()[-900:])
    p.terminate()
    try: p.wait(90)
    except subprocess.TimeoutExpired: p.kill(); p.wait()


def kern(tr):
    EV = re.compile(r'^\{"name":"(.*?)","ph":"X","pid":\d+,"tid":\d+,"ts":([\d.]+),"dur":([\d.]+),"args":\{"queue_id"'); d = collections.defaultdict(lambda: [0, 0.0]); fs = glob.glob(tr[:-5] + "*")
    for l in open(max(fs, key=os.path.getsize), errors="replace") if fs else []:
        q = EV.match(l)
        if q: n = re.sub(r"\(.*", "", re.sub(r"^\w+ (?=\w)", "", q[1].replace("(anonymous namespace)::", "").replace("(ggml_type)", "T").replace("static ", "")))[:130]; d[n][0] += 1; d[n][1] += float(q[3]) / 1000
    [os.remove(x) for x in fs]; return {k: [v[0], round(v[1], 1)] for k, v in d.items()}


def kld(bins):
    tf = os.path.join(W, "kld.txt"); open(tf, "w").write("\n\n".join(t["d16k"] for t in TX)); M = P("Inkling-2-Mini-UD-Q4_K_XL.gguf"); L = []
    for c, n in ((8192, 2), (16384, 1)):
        base = os.path.join(W, "base%d.bin" % c); t = time.time(); com = ["-m", M, "-f", tf, "-c", str(c), "--chunks", str(n), "--kl-divergence-base", base, "--flash-attn", "on", "--threads", "16", "--verbosity", "4"]; exe = bins["x"] + "/llama-perplexity"
        rc = V.run([exe] + com + ["-ngl", "0", "--device", "none", "-b", "1024", "-ub", "512"], O + "/kld_base%d.log" % c, env=env(bins, "x"), timeout=2700); log("CPU reference", c, "rc", rc, "%.0f s" % (time.time() - t))
        if rc or not os.path.exists(base): void.append("KLD reference %d" % c); continue
        K = {}
        for a, ub in (("x", 1024), ("x", 512), ("on", 1024), ("moe", 1024), ("all", 1024)):
            lf = O + "/kld_%s_%d_%d.log" % (a, ub, c); rc = V.run([bins[LIB[a]] + "/llama-perplexity"] + com + ["--kl-divergence", "-ngl", "99", "--fit", "off", "-b", "1024", "-ub", str(ub)], lf, env=env(bins, a), timeout=1200); t = open(lf, errors="replace").read()
            m = re.findall(r"Mean\s+KLD:\s+([-\d.]+)", t); top = re.findall(r"Same top:\s+([\d.]+)", t); mx = re.findall(r"Maximum KLD:\s+([-\d.]+)", t)
            if rc or not m: void.append("KLD %s %d %d rc %s" % (a, ub, c, rc)); continue
            if (NEW in t) != (a != "x") or (MOE in t) != (a in ("moe", "all")): void.append("KLD %s %d: kernel" % (a, c))
            K[(a, ub)] = float(m[-1]); L.append("| %d x %d | %s | %d | %s | %s | %s |" % (n, c, a, ub, m[-1], (mx or ["-"])[-1], (top or ["-"])[-1]))
        os.remove(base)
        if len(K) == 5:
            lim = K[("x", 1024)] + max(0.1 * K[("x", 1024)], abs(K[("x", 1024)] - K[("x", 512)])); ok = K[("moe", 1024)] <= lim; L.append("| %d x %d | limit for moe at 1,024 | | %.6f | | %s |" % (n, c, lim, "PASS" if ok else "FAIL"))
            if not ok: bad.append("KLD at %d" % c)
    return ["", "## KLD against the CPU on the same file, second half of each context", "| contexts | arm | micro-batch | mean KLD | largest | same top token |", "|---|---|---|---|---|---|"] + L


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]
    dl = lambda f: V.fetch(f[0], P(f[1]), f[2]); ex = cf.ThreadPoolExecutor(2); fm = [ex.submit(dl, (HF + n, n, s)) for n, s in GGUF]
    with cf.ThreadPoolExecutor(3) as e2: R = list(e2.map(dl, F))
    [log(*x) for x in R]
    if not all(x[0] for x in R): void.append("download"); return
    d = os.path.join(W, "bins", "rel"); tarfile.open(P("b.tgz")).extractall(d); bins = {"rel": d}
    if DRY: bins["x"] = bins["pin"] = d
    else: build(bins)
    if "pin" not in bins: return
    T = ["", "## op tests"]; K = {}
    for a, op in (("moe", "FLASH_ATTN_EXT_BANDED"), ("off", "MOE_FFN_SITU"), ("moe", "MOE_FFN_SITU"), ("moe", "MUL_MAT_ID")):
        lf = "%s/op_%s_%s.log" % (O, a, op); rc = V.run([bins[LIB[a]] + "/test-backend-ops", "test", "-b", "ROCm0", "-o", op], lf, env=env(bins, a), timeout=2400); t = open(lf, errors="replace").read(); k = t.count(NEW if op[0] == "F" else MOE)
        T.append("- %s %s: rc %d, %s, lines of the new kernel %d" % (a, op, rc, (re.findall(r"\d+/\d+ tests passed", t) or ["no count"])[-1], k)); log(T[-1])
        if rc: bad.append("op tests %s %s" % (a, op)); T += ["  - " + re.sub(r"\x1b\[[0-9;]*m", "", l)[:300] for l in t.splitlines() if "FAIL" in l][:12]
        if op != "MUL_MAT_ID" and (k > 0) != (a == "moe"): void.append("op tests %s %s: kernel" % (a, op))
    for f in fm: log(*f.result())
    if not all(f.result()[0] for f in fm): void.append("model download"); return
    save = lambda: (json.dump(rows, open(O + "/rows.json", "w")), json.dump(K, open(O + "/kern.json", "w")))
    for s, rr in (("pp8k", 1), ("pp32k", 2)):
        for r in range(rr):
            for a in ("x", "on", "moe", "all")[::1 if r == 0 else -1]:
                tr = "%s/trace_%s_%s%d.json" % (W, a, s, r); start(bins, a, 0, [s], tr)
                try: K.setdefault(s, {}).setdefault(a, []).append(kern(tr))
                except Exception: void.append("kernel table %s" % a); log(traceback.format_exc()[-600:])  # noqa: BLE001
    save(); arms = ("x", "off", "on", "moe", "all")
    for r in range(ROUNDS):
        for a in arms[2 * r % 5:] + arms[:2 * r % 5]: start(bins, a, r, ["new", "pp8k", "pp32k"])
        save()
    N = ["", "## prompts (tok/s) and writing (ms per step), median of %d starts" % ROUNDS, "| cell | " + " | ".join(arms) + " | off / x | on / x | moe / x | all / x |", "|" + "---|" * (len(arms) + 4)]; q = {}
    for s, nm, f in (("pp8k", "8K prompt", lambda z: z["n"] / z["ms"] * 1000), ("pp32k", "32K prompt", lambda z: z["n"] / z["ms"] * 1000), ("new", "writing, new text", lambda z: z["dms"] / max(1, z["dn"] - z["da"])), ("pp8k", "writing after 8K", lambda z: z["dms"] / max(1, z["dn"] - z["da"])), ("pp32k", "writing after 32K", lambda z: z["dms"] / max(1, z["dn"] - z["da"]))):
        v = {a: [f(z) for z in rows if z["arm"] == a and z["cell"] == s and not z["trace"]] for a in arms}
        if not all(v.values()): void.append("cell " + nm); continue
        m = {a: st.median(z) for a, z in v.items()}; N.append("| %s | " % nm + " | ".join("%.1f (%.1f to %.1f)" % (m[a], min(v[a]), max(v[a])) for a in arms) + " | " + " | ".join("%.3f" % (m[a] / m["x"]) for a in arms[1:]) + " |"); q[nm] = m["moe"] / m["on" if "prompt" in nm else "x"]
    for nm, lo in (("8K prompt", 1.05), ("32K prompt", 1.05)):
        if q.get(nm, 0) < lo: bad.append("%s %.3f, limit %.2f" % (nm, q.get(nm, 0), lo))
    for nm in ("writing, new text", "writing after 8K"):
        if q.get(nm, 9) > 1.01: bad.append("%s %.3f" % (nm, q.get(nm, 9)))
    Q = {(z["cell"], z["round"], z["arm"]): z["lp"] for z in rows if not z["trace"]}; k = [z for z in Q if z[2] == "x"]; same = {a: sum(Q[z] == Q.get(z[:2] + (a,)) for z in k) for a in arms[1:]}; TT = {(z["cell"], z["round"], z["arm"]): z["text"] for z in rows if not z["trace"]}
    N.append("- replies and log probabilities equal x: off %d, on %d, moe %d of %d requests; texts of on equal x: %d, of moe: %d" % (same["off"], same["on"], same["moe"], len(k), sum(TT[z] == TT.get(z[:2] + ("on",)) for z in k), sum(TT[z] == TT.get(z[:2] + ("moe",)) for z in k)))
    if same["off"] != len(k) or not k: bad.append("off differs from x")
    for s, ks in K.items():
        al = {n for a in ks for w in ks[a] for n in w}; g = lambda a, n: st.mean([w.get(n, [0, 0])[1] for w in ks[a]]); c = lambda a, n: ks[a][0].get(n, [0, 0])[0]
        N += ["", "## kernel time of one %s prompt, ms (launches)" % s, "| kernel | " + " | ".join(ks) + " |", "|" + "---|" * (len(ks) + 1)]
        for n in sorted(al, key=lambda n: -max(g(a, n) for a in ks))[:32]: N.append("| %s | " % n + " | ".join("%.0f (%d)" % (g(a, n), c(a, n)) for a in ks) + " |")
        N.append("| all kernels | " + " | ".join("%.0f" % sum(g(a, n) for n in al if not n.startswith(("0x", "hip"))) for a in ks) + " |")
    json.dump({"N": N, "T": T, "S": S, "void": void, "bad": bad}, open(O + "/part.json", "w")); write(N + T); KL = [] if DRY else kld(bins); write(N + T + KL)


def write(x):
    L = ["# Inkling 2 prompts on gfx1151 ROCm: x = published b13656-mix-d67e382 rebuilt, off / on / moe = with pin.patch", "void: %s" % void, "limits missed: %s" % bad, "", "## buffers"] + S + x; open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)


if __name__ == "__main__":
    try: main()
    finally:
        if not os.path.exists(O + "/SUMMARY.md"): open(O + "/SUMMARY.md", "w").write("void: %s\n" % (void or ["no result"]))
