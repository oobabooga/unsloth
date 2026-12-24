#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""fix5.py: Gemma-4-26B 31K prompts on gfx1151 ROCm. The published b13656-mix-d67e382 package with libggml-hip.so rebuilt from the published source with the release's own ROCm nightly, no ccache:
x = the source as published (control), pin = with pin.patch (exact value sums of head 512 prompts kept in the output of the kernel, gfx1151 only). Also decode, op tests and the fp64 test.
Public files only, sha256 checked, no token. Result: out/SUMMARY.md, rows.json, kern.json."""
import collections, hashlib, concurrent.futures as cf, glob, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback, urllib.request
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = V.log
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/"; A, B = "b13171-mix-036ab38", "b13656-mix-d67e382"; PK = "app-%s-linux-x64-rocm-gfx1151.tar.gz"
HF = "https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/"
F = [(REL % A + PK % A, "a.tgz", "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b"), (REL % B + PK % B, "b.tgz", "e0e5afb80b05df52970c2e080f95197d1968491a727e238d0932f8cbdedd947b"),
     (REL % B + "llama.cpp-source-%s.tar.gz" % B, "s.tgz", "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a"),
     (HF + "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"), (HF + "mtp-gemma-4-26B-A4B-it.gguf", "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b")]
ROCM = ("https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz", "rocm.tgz", None); CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
void, rows = [], []; PORT = 18461; PL = json.load(open(HERE + "/plans.json")); TX = json.load(open(HERE + "/prompts.json"))["rounds"]
P = lambda *x: os.path.join(W, "m", *x)


TILE = "ggml/src/ggml-cuda/fattn-tile.cuh"
EDIT = {"v1": [("const bool fp16_sum = n_head_log2 & FATTN_FP16_SUM_BIT;", "constexpr bool fp16_sum = false;")]}
FLAG = {"i": "-amdgpu-sched-strategy=max-ilp", "t": "-amdgpu-use-amdgpu-trackers=1", "m": "-amdgpu-sched-strategy=max-memory-clause"}
HC = "ggml/src/ggml-hip/CMakeLists.txt"
EDIT["v2"] = EDIT["v1"] + [
    ("    half2 * VKQ_h2 = VKQ_tile;\n", "    half2 * VKQ_h2 = VKQ_tile;\n    float VKQ_scale[cpw];\n"),
    ("                    const float val_scale = fp16_sum ? 0.0f : KQ_max_scale;\n                    val.x *= val_scale;\n                    val.y *= val_scale;\n", "                    VKQ_scale[jc] = KQ_max_scale;\n"),
    ("            VKQ[i].x += VKQ_f2.x;\n            VKQ[i].y += VKQ_f2.y;\n", "            const float s = VKQ_scale[i/((DVp/2)/warp_size)];\n            VKQ[i].x = VKQ[i].x*s + VKQ_f2.x;\n            VKQ[i].y = VKQ[i].y*s + VKQ_f2.y;\n")]


def build(bins):
    R = os.path.join(W, "rocm"); os.makedirs(R); t = time.time()
    if V.run(["tar", "xzf", P("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    log("rocm unpacked %.0f s" % (time.time() - t)); os.environ.update(ROCM_PATH=R, HIP_PATH=R); S = os.path.join(W, "src"); tarfile.open(P("s.tgz")).extractall(S); S = os.path.join(S, os.listdir(S)[0]); C = R + "/lib/llvm/bin/clang"; two = (TILE, "ggml/src/ggml-cuda/fattn-common.cuh"); hc = open(os.path.join(S, HC)).read(); tf = os.path.join(S, "tests/test-fattn-sum.cpp"); q = open(tf).read(); w = "const int64_t n_head      = 4;"; assert q.count(w) == 1; open(tf, "w").write(q.replace(w, 'const int64_t n_head      = getenv("NH") ? atoi(getenv("NH")) : 4;')); keep = {f: open(os.path.join(S, f)).read() for f in two}; orig = keep[TILE]
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++"]
    for b in ("x", "pin"):
        t = time.time(); D = os.path.join(W, "build"); q = orig
        for x, y in EDIT.get(b, []):
            if q.count(x) != 1: void.append("edit %s: %d places" % (b, q.count(x))); return
            q = q.replace(x, y)
        if b == "pin":
            open(os.path.join(S, TILE), "w").write(orig)
            if V.run(["patch", "-p1", "-d", S, "-i", HERE + "/pin.patch"], O + "/patch.log"): void.append("patch"); return
            q = open(os.path.join(S, TILE)).read()
        log(b, "sha256 of the kernel file", hashlib.sha256(q.encode()).hexdigest()); fg = None
        add = "" if fg is None else '\nforeach(f ${GGML_SOURCES_ROCM})\n    if (f MATCHES "fattn-tile-instance-.*dkq512")\n        set_source_files_properties(${f} PROPERTIES COMPILE_FLAGS "-Xarch_device -mllvm=%s")\n    endif()\nendforeach()\n' % fg
        for f, z in ((TILE, q), (two[1], keep[two[1]]), (HC, hc + add)):
            if open(os.path.join(S, f)).read() != z: open(os.path.join(S, f), "w").write(z)
        if not os.path.exists(D + "/build.ninja") and V.run(["cmake", "-S", S, "-B", D] + fl + [], O + "/cmake.log"): void.append("cmake " + b); continue
        if V.run(["cmake", "--build", D, "--target", "ggml-hip", *(("test-backend-ops", "test-fattn-sum") if b == "x" else ()), "-j", str(os.cpu_count() or 16)], O + "/build_%s.log" % b): void.append("build " + b); continue
        nf = subprocess.run(["ninja", "-C", D, "-t", "commands", "ggml-hip"], capture_output=True, text=True).stdout.count("-mllvm=" + (fg or "-amdgpu"))
        if nf != (3 if fg else 0): void.append("%s: flag on %d files" % (b, nf))
        so = next(x for x in glob.glob(D + "/**/libggml-hip.so*", recursive=True) if not os.path.islink(x)); d = os.path.join(W, "bins", b); shutil.copytree(bins["r15"], d, symlinks=True); dst = d + "/libggml-hip.so"; os.path.lexists(dst) and os.remove(dst); shutil.copy(so, dst)
        z = open(so, "rb").read(); log("built", b, "%.0f s" % (time.time() - t), "release compiler:", CLANG in z, "sum switch string:", b"FA_FP16_SUM" in z); bins[b] = d
        if CLANG not in z: void.append(b + ": not the release compiler")
        if b"FA_FP16_SUM" not in z: void.append(b + ": sum code")


def chat(text, n=8):
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "top_p": 1, "seed": 1, "logprobs": True, "top_logprobs": 5}
    j = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=900)); return dict(j["timings"], lp=[[y["token"], round(y["logprob"], 6)] + [round(z["logprob"], 6) for z in y["top_logprobs"]] for y in ((j["choices"][0].get("logprobs") or {}).get("content") or [])])


def start(bins, arm, r, trace=None):
    b = "r15" if arm == "r15b" else arm; pl = PL["r142" if b == "r142" else "r15"]; d = bins[b]; e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(pl["env"], LD_LIBRARY_PATH=d)
    if trace: e.update(GPU_CLR_PROFILE_OUTPUT=trace, GGML_CUDA_DISABLE_GRAPHS="1")
    lf = "%s/srv_%s_%s.log" % (O, arm, "prof%s" % r if trace else r); p = subprocess.Popen([d + "/llama-server"] + [P(x[1:]) if x[0] == "@" else x for x in pl["argv"]] + ["--host", "127.0.0.1", "--port", str(PORT)], stdout=open(lf, "w"), stderr=subprocess.STDOUT, env=e)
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
            m = chat(t); rows.append({"arm": arm, "round": r, "cell": s, "n": m["prompt_n"], "ms": m["prompt_ms"], "trace": bool(trace), "lp": m["lp"], "dn": m["predicted_n"], "dms": m["predicted_ms"]}); log(arm, r, s, m["prompt_n"], "%.1f tok/s" % m["prompt_per_second"])
        if not trace:
            m = chat(y["pp8k"] + "\n\nRetell this chapter in your own words.", 200); rows.append({"arm": arm, "round": r, "cell": "decode", "n": m["prompt_n"], "ms": m["prompt_ms"], "trace": False, "lp": m["lp"], "dn": m["predicted_n"], "dms": m["predicted_ms"]}); log(arm, r, "decode %d tokens %.1f tok/s" % (m["predicted_n"], m["predicted_per_second"]))
    except Exception as x:  # noqa: BLE001
        void.append("%s round %s: %r" % (arm, r, x)); log(traceback.format_exc()[-600:])
    p.terminate()
    try: p.wait(90)
    except subprocess.TimeoutExpired: p.kill(); p.wait()
    t = open(lf, errors="replace").read(); cur = collections.defaultdict(list)
    for m in re.finditer(r"task (\d+) \| prompt processing, n_tokens =\s*(\d+), progress = [\d.]+, t =\s*([\d.]+) s", t): cur[m[1]].append((int(m[2]), float(m[3])))
    return [c for c in cur.values() if c and c[-1][0] > 20000]


def kern(tr):
    EV = re.compile(r'^\{"name":"(.*?)","ph":"X","pid":\d+,"tid":\d+,"ts":([\d.]+),"dur":([\d.]+),"args":\{"queue_id"'); E = []; fs = glob.glob(tr[:-5] + "*")
    for l in open(max(fs, key=os.path.getsize), errors="replace") if fs else []:
        m = EV.match(l)
        if m: E.append((float(m[2]), float(m[3]) / 1000, re.sub(r"\(.*", "", re.sub(r"^\w+ (?=\w)", "", m[1].replace("(anonymous namespace)::", "").replace("(ggml_type)", "T").replace("static ", "")))[:130]))
    E.sort(); d = collections.defaultdict(lambda: [0, 0.0, []])
    for _, t, n in E: d[n][0] += 1; d[n][1] += t; "flash_attn" in n and t > 0.4 and d[n][2].append(round(t, 2))
    [os.remove(x) for x in fs]; return {k: [v[0], round(v[1], 1), v[2]] for k, v in d.items()}


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]
    with cf.ThreadPoolExecutor(6) as ex: R = list(ex.map(lambda f: V.fetch(f[0], P(f[1]), f[2]), F + [ROCM]))
    [log(*x) for x in R]
    if not all(x[0] for x in R): void.append("download"); return
    bins = {}
    for b, f in (("r142", "a.tgz"), ("r15", "b.tgz")): d = os.path.join(W, "bins", b); tarfile.open(P(f)).extractall(d); bins[b] = d
    build(bins); arms = [a for a in ("r142", "r15", "x", "pin", "r15b") if a in bins or a == "r15b"]; C = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in range(3):
        for i in range(len(arms)):
            a = arms[(i + 2 * r) % len(arms)]
            for c in start(bins, a, r):
                for (n0, t0), (n1, t1) in zip([(0, 0)] + c, c):
                    if n1 - n0 == 2048: C[n1][a].append(t1 - t0)
        json.dump(rows, open(O + "/rows.json", "w"), indent=1)
    json.dump(rows, open(O + "/rows.json", "w"), indent=1); K = {}
    for r in range(2):
        for a in ([x for x in arms if x in bins][::-1] if r else [x for x in arms if x in bins]):
            tr = "%s/trace_%s%d.json" % (W, a, r); start(bins, a, 0, tr)
            try: K.setdefault(a, []).append(kern(tr))
            except Exception: void.append("kernel table " + a); log(traceback.format_exc()[-600:])  # noqa: BLE001
    json.dump(K, open(O + "/kern.json", "w")); OP = ["", "## op tests"]
    for a in ("pin",):
        if a not in bins: continue
        for t in ("test-backend-ops", "test-fattn-sum"): shutil.copy(os.path.join(W, "build", "bin", t), bins[a])
        e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e["LD_LIBRARY_PATH"] = bins[a] + ":" + os.path.join(W, "build", "bin")
        for n, c, x in (("fp64 gqa4", ["test-fattn-sum"], {"NH": "4"}), ("fp64 gqa8", ["test-fattn-sum"], {"NH": "8"}), ("fp64 gqa8 100K", ["test-fattn-sum", "102400"], {"NH": "8"}), ("fp64 gqa8 short", ["test-fattn-sum", "1500"], {"NH": "8"}), ("ops", ["test-backend-ops", "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT"], {})):
            lf = "%s/op_%s_%s.log" % (O, a, n.replace(" ", "_")); rc = V.run([bins[a] + "/" + c[0]] + c[1:], lf, env=dict(e, **x), timeout=1800); t = open(lf, errors="replace").read(); ps = re.findall(r"(\d+)/(\d+) tests passed", t); OP.append("- %s %s: rc %d %s" % (a, n, rc, ps[-1:])); OP += ["  - " + z.strip()[:200] for z in t.splitlines() if ("rms error" in z and "head= 512" in z) or "FAIL" in z or "checked" in z][:40]; log(OP[-1][:200])
            if rc and a != "r15": void.append("%s %s rc %d" % (a, n, rc))
    L = ["# Gemma-4-26B prompts on gfx1151 ROCm: r142 = b13171-mix-036ab38, r15 = published b13656-mix-d67e382, x = rebuilt, pin = rebuilt with pin.patch", "void: %s" % void, "", "## tok/s, median of 3 starts (min to max), against r142"]
    for s in ("pp8k", "pp32k", "pp32k2"):
        v = {a: [x["n"] / x["ms"] * 1000 for x in rows if x["arm"] == a and x["cell"] == s and not x["trace"]] for a in arms}
        L.append("- %s: " % s + "; ".join("%s %.1f (%.1f to %.1f) %+.1f%%" % (a, st.median(z), min(z), max(z), 100 * (st.median(z) / st.median(v["r142"]) - 1)) for a, z in v.items() if z and v["r142"]))
    v = {a: [x["dn"] / x["dms"] * 1000 for x in rows if x["arm"] == a and x["cell"] == "decode"] for a in arms}; L.append("- decode: " + "; ".join("%s %.1f (%.1f to %.1f) %+.1f%%" % (a, st.median(z), min(z), max(z), 100 * (st.median(z) / st.median(v["r142"]) - 1)) for a, z in v.items() if z and v["r142"]))
    L += OP
    L += ["", "## seconds per 2,048 tokens by depth", "| depth | " + " | ".join(arms) + " |", "|" + "---|" * (len(arms) + 1)] + ["| %d | " % n + " | ".join("%.3f" % st.median(C[n][a]) if C[n].get(a) else "-" for a in arms) + " |" for n in sorted(C) if len(C[n]) > 2]
    L += ["", "## kernel time of one 31K prompt, ms, two starts", "| kernel | " + " | ".join(K) + " |", "|" + "---|" * (len(K) + 1)]
    al = {k for v in K.values() for w in v for k in w if not k.startswith(("0x", "hip"))}; f = lambda a, k: [w.get(k, [0, 0.0])[1] for w in K[a]]
    for k in sorted(al, key=lambda k: -max(max(f(a, k)) for a in K))[:24]: L.append("| %s | " % k + " | ".join(" / ".join("%.0f" % x for x in f(a, k)) for a in K) + " |")
    Q = lambda a: [x["lp"] for x in rows if x["arm"] == a and not x["trace"]]
    L += ["", "## first 8 tokens and logprobs of every prompt equal to r15"] + ["- %s: %d of %d equal, tokens %d of %d" % (a, sum(p == q for p, q in zip(Q(a), Q("r15"))), len(Q("r15")), sum([t[0] for t in p] == [t[0] for t in q] for p, q in zip(Q(a), Q("r15"))), len(Q("r15"))) for a in arms if a != "r15"]
    open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)


if __name__ == "__main__":
    try: main()
    finally:
        if not os.path.exists(O + "/SUMMARY.md"): open(O + "/SUMMARY.md", "w").write("void: %s\n" % (void or ["no result"]))
