#!/usr/bin/env python3
"""Qwen4-35B-A3B on gfx1151 ROCm, plain b13559 (commit checked, only a call counter added): at 16K tokens flash attention on and off give different logits (KLD 0.58), at 64K they agree (0.008).
Which one is off? CPU and GPU, each with flash attention on and off, and micro-batch 256, on the same text at 16K, 32K and 64K. hipBLAS products in fp32 everywhere, F16 KV."""
import array, json, os, re, shutil, struct, subprocess, sys, threading, time, traceback
import vks as V
import fa
import pinrun as P
log = V.log; HERE = P.HERE; ST = {"void": [], "runs": {}, "kld": {}, "blocks": {}}; NP, ND = 1024, 256
REPO, REV = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
FILES = [("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b", 11876524128), ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240)]
CPU = {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}; F32 = {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}
ARMS = [("GPU, off", 0, 512, F32), ("GPU, on", 1, 512, F32), ("GPU, off, 256", 0, 256, F32), ("GPU, on, 256", 1, 256, F32), ("CPU, off", 0, 512, CPU), ("CPU, on", 1, 512, CPU)]
PAIRS = [("CPU, off", x) for x in ("CPU, on", "GPU, off", "GPU, on", "GPU, off, 256", "GPU, on, 256")] + [("GPU, off", "GPU, on"), ("GPU, off", "GPU, off, 256"), ("GPU, on", "GPU, on, 256")]


def save():
    L = ["# Qwen4-35B-A3B UD-IQ2_XXS, flash attention on and off, CPU and gfx1151 ROCm, b13559", "void: %s" % ST["void"], "", "| tokens | reference | arm | KLD prompt | KLD answer | same top token, prompt | answer | positions above 0.5 |", "|---|---|---|---|---|---|---|---|"] + ["| %s | %s |" % (k, " | ".join(v)) for k, v in ST["kld"].items()]
    L += ["", "KLD by blocks of 128 positions (8 prompt blocks, 2 answer blocks)"] + ["- %s: %s" % x for x in ST["blocks"].items()] + ["", "## Runs"] + ["- %s: %s" % (k, json.dumps(v)) for k, v in ST["runs"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1); return L


def build(W):
    S, B = os.path.join(W, "llama_src"), os.path.join(W, "build")
    for _ in range(3):
        if not subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", fa.TAG, "https://github.com/ggml-org/llama.cpp", S], timeout=1800).returncode:
            break
        shutil.rmtree(S, ignore_errors=True); time.sleep(20)
    head = subprocess.run(["git", "-C", S, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != fa.COMMIT:
        ST["void"].append("source %r" % head); return None
    P.count_patch(S); C = "/opt/rocm/lib/llvm/bin/clang"; t = time.time()
    fl = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DGGML_OPENMP=OFF", "-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DCMAKE_PREFIX_PATH=/opt/rocm",
          "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++", "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    if V.run(["cmake", "-S", S, "-B", B] + fl, os.path.join(V.OUT, "cmake.log")) or V.run(["cmake", "--build", B, "--target", "llama", "ggml-hip", "-j", str(os.cpu_count() or 16)], os.path.join(V.OUT, "build.log")):
        ST["void"].append("build"); return None
    d = os.path.join(B, "bin")
    if V.run([C + "++", "-std=c++17", "-O3", "-march=haswell", "-I" + S + "/include", "-I" + S + "/ggml/include", os.path.join(HERE, "klong.cpp"), "-L" + d, "-lllama", "-lggml", "-lggml-base", "-lpthread", "-Wl,-rpath,$ORIGIN", "-o", os.path.join(d, "klong")], os.path.join(V.OUT, "klong_build.log")):
        ST["void"].append("klong"); return None
    log("built %.0f s" % (time.time() - t)); return d


def cell(W, d, m, f, n):
    X = os.path.join(d, "klong"); have = {}
    for i, (a, on, ub, ev) in enumerate(ARMS):
        if a.startswith("CPU") and n > 40000:   # 64K is the control, GPU only
            continue
        o = os.path.join(W, "arm%d.bin" % i); e = P.env(d, None); e.pop("GGML_CUDA_CUBLAS_COMPUTE_TYPE", None); e.update(ev); t0 = time.time()
        rc, t = P.cap([X, "run", m, f, n, NP, ND, on, ub, o], "run.log", e, 5400); c = P.cnt(t); r = ST["runs"]["%d | %s" % (n, a)] = {"rc": rc, "s": round(time.time() - t0), "line": (re.findall(r"RUN .*", t) or [t[-400:]])[0], "tile calls": c, "GPU buffer": (re.findall(r"ROCm0 model buffer size =\s*[\d.]+", t) or [None])[0]}; log(n, a, r)
        if rc or (a[:3] == "GPU") != bool(r["GPU buffer"]) or (c and not a.startswith("GPU, on")):
            ST["void"].append("%d %s: rc %s, calls %s, %s" % (n, a, rc, c, r["GPU buffer"]))
        else:
            have[a] = o
        save()
    for x, y in PAIRS:
        if x in have and y in have:
            k = os.path.join(W, "k.bin"); rc, t = P.cap([X, "cmp", have[x], have[y], k], "run.log", P.env(d, None))
            if rc:
                ST["void"].append("cmp %s" % t[-200:]); continue
            b = open(k, "rb").read(); z = array.array("f"); z.frombytes(b[16:]); v = [z[4 * i] for i in range(NP + ND)]; s = [z[4 * i + 1] for i in range(NP + ND)]; mean = lambda q: sum(q) / len(q)  # noqa: E731
            q = "%d | %s | %s" % (n, x, y); ST["kld"][q] = ["%.6f" % mean(v[:NP]), "%.6f" % mean(v[NP:]), "%.1f%%" % (100 * mean(s[:NP])), "%.1f%%" % (100 * mean(s[NP:])), "%d of %d" % (sum(w > 0.5 for w in v), len(v))]; ST["blocks"][q] = " ".join("%.4f" % mean(v[i:i + 128]) for i in range(0, NP + ND, 128)); log(q, ST["kld"][q], ST["blocks"][q]); save()
    for o in have.values():
        os.remove(o)


def main():
    W = os.path.abspath(sys.argv[sys.argv.index("--work") + 1]); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True); m = os.path.join(W, "m", os.path.basename(FILES[0][0])); R = []
    th = threading.Thread(target=lambda: R.extend(V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (REPO, REV, f), os.path.join(W, "m", os.path.basename(f)), x, n) for f, x, n in FILES)); th.start()
    try:
        d = build(W); th.join(); log("model", R)
        if len(R) != 2 or not all(x[0] for x in R):
            ST["void"].append("download")
        elif d:
            wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read(); u, e, a = "<|im_start|>user\n", "<|im_end|>\n", "<|im_start|>assistant\n"; docs = "".join("%sSummarise this text in three paragraphs.\n\n%s%s%s%s%s" % (u, wiki[9000*i:9000*i+5000], e, a, wiki[9000*i+5000:9000*i+9000], e) for i in range(140))
            f = os.path.join(W, "text.txt"); open(f, "w", encoding="utf-8").write(docs[:130000] + open(os.path.join(HERE, "chat_q35.txt"), encoding="utf-8").read())   # the text of the R9700 run
            for n in (16384, 65528, 24576, 12288):
                cell(W, d, m, f, n)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    print("\n".join(save()), flush=True)


main()
