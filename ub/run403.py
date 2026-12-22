#!/usr/bin/env python3
"""row 403: why is a 512-token micro-batch less exact than a 256-token one on gfx1151? b13559 (commit checked), test-only environment switches, one switch at a time.
KLD against the CPU backend, Qwen3.5-9B UD-Q4_K_XL, the model's own chat answers (chat_q35.txt), 8K and 32K."""
import argparse, array, collections, glob, json, os, random, re, shutil, statistics as S, subprocess, sys, time, traceback
import vks as V
import fa
HERE = os.path.dirname(os.path.abspath(__file__)); log = V.log; ST = {"void": [], "kld": {}, "bench": {}}
SW = ("R403_Q6_LIMIT", "R403_MMQ_OFF", "R403_FA_TILE", "GGML_CUDA_DISABLE_FUSION", "GGML_CUDA_CUBLAS_COMPUTE_TYPE")
# name: (micro-batch, switches)
ARMS = [("ub512", 512, {}), ("ub512 again", 512, {}), ("ub256", 256, {}),
        ("ub512, fusions off", 512, {"GGML_CUDA_DISABLE_FUSION": "1"}), ("ub512, attention tile kernel", 512, {"R403_FA_TILE": "1"}), ("ub512, WMMA matrix products off (all hipBLAS)", 512, {"R403_MMQ_OFF": "1"}),
        ("ub512, Q6_K stays on WMMA", 512, {"R403_Q6_LIMIT": "100000"}), ("ub256, Q6_K on hipBLAS", 256, {"R403_Q6_LIMIT": "8"}),
        ("ub512, hipBLAS in fp32", 512, {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32"}), ("ub512, hipBLAS in bf16", 512, {"GGML_CUDA_CUBLAS_COMPUTE_TYPE": "bf16"})]

CTX, TAG, REF_SW = ((8192, 4), (32768, 2)), "", None  # REF_SW: switches of a GPU reference, None = the CPU backend


def edit(Sd):
    def sub(f, a, b, n=1):
        p = os.path.join(Sd, f); q = open(p).read(); assert q.count(a) == n, (f, a, q.count(a)); open(p, "w").write(q.replace(a, b))
    M = "ggml/src/ggml-cuda/"
    sub(M + "mmq.cu", "#include <cstdint>\n", "#include <cstdint>\n#include <cstdlib>\n")
    sub(M + "mmq.cu", "    if (amd_wmma_available(cc)) {\n        if (GGML_CUDA_CC_IS_RDNA3(cc)", "    if (amd_wmma_available(cc)) {\n        static const char * t_off = getenv(\"R403_MMQ_OFF\");\n        static const char * t_q6 = getenv(\"R403_Q6_LIMIT\");\n        if (t_off != nullptr && n_experts == 0) {\n            return false;\n        }\n        if (t_q6 != nullptr && type == GGML_TYPE_Q6_K && n_experts == 0) {\n            return ne11 <= atoi(t_q6);\n        }\n        if (GGML_CUDA_CC_IS_RDNA3(cc)")
    sub(M + "fattn.cu", "    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256)", "    static const char * t_tile = getenv(\"R403_FA_TILE\");\n    if (t_tile != nullptr && Q->ne[1] > 8) {\n        return tile_kernel;\n    }\n    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256)")
    sub(M + "fattn.cu", "            ggml_cuda_flash_attn_ext_tile(ctx, dst);\n", "            { static struct c { long n = 0; ~c() { fprintf(stderr, \"R403_COUNT attention tile, prompt batches: %ld\\n\", n); } } t_c; t_c.n += dst->src[0]->ne[1] > 8; }\n            ggml_cuda_flash_attn_ext_tile(ctx, dst);\n")
    sub(M + "fattn.cu", "            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);\n", "            { static struct c { long n = 0; ~c() { fprintf(stderr, \"R403_COUNT attention wmma, prompt batches: %ld\\n\", n); } } t_c; t_c.n += dst->src[0]->ne[1] > 8; }\n            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);\n")
    sub(M + "mm.cu", "static __global__ void k_compute_batched_ptrs(", """#include <cstdio>
#include <map>
#include <string>
static struct r403_count {
    std::map<std::string, long> n;
    void add(const char * k, const ggml_tensor * a, const ggml_tensor * b, const char * t) { if (b->ne[1] > 8) { n[std::string(k) + " " + ggml_type_name(a->type) + t]++; } }
    ~r403_count() { for (auto & x : n) { fprintf(stderr, "R403_COUNT %s: %ld\\n", x.first.c_str(), x.second); } }
} r403_cnt;

static __global__ void k_compute_batched_ptrs(""")
    sub(M + "mm.cu", "    switch (compute_type) {\n        case GGML_TYPE_F32:\n            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>", "    r403_cnt.add(\"hipblas\", src0, src1, compute_type == GGML_TYPE_F32 ? \" in fp32\" : compute_type == GGML_TYPE_F16 ? \" in fp16\" : \" in bf16\");\n    switch (compute_type) {\n        case GGML_TYPE_F32:\n            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>")
    sub(M + "mm.cu", "        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);\n", "        r403_cnt.add(\"wmma\", src0, src1, \"\");\n        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);\n")
    P = "tools/perplexity/perplexity.cpp"
    sub(P, "common_tokenize(ctx, params.prompt, true);", 'common_tokenize(ctx, params.prompt, true, getenv("PPL_SPECIAL") != nullptr);', 2)
    sub(P, "    std::sort(kld_values.begin(), kld_values.end());", '    if (const char * f = getenv("KLD_DUMP")) { FILE * o = fopen(f, "wb"); fwrite(kld_values.data(), 4, kld_values.size(), o); fclose(o); }\n    std::sort(kld_values.begin(), kld_values.end());')
    for a, b, n in fa.PPL:
        sub(P, a, b, n)


def build(W):
    Sd, Bd = os.path.join(W, "llama_src"), os.path.join(W, "build")
    for _ in range(3):
        if not subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", fa.TAG, "https://github.com/ggml-org/llama.cpp", Sd], timeout=1800).returncode:
            break
        shutil.rmtree(Sd, ignore_errors=True); time.sleep(20)
    head = subprocess.run(["git", "-C", Sd, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != fa.COMMIT:
        ST["void"].append("source %r" % head); return None
    edit(Sd); subprocess.run(["git", "-C", Sd, "diff"], stdout=open(os.path.join(V.OUT, "test.patch"), "w")); C = "/opt/rocm/lib/llvm/bin/clang"; t = time.time()
    fl = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DGGML_OPENMP=OFF", "-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF",
          "-DCMAKE_PREFIX_PATH=/opt/rocm", "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++", "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    if V.run(["cmake", "-S", Sd, "-B", Bd] + fl, os.path.join(V.OUT, "cmake.log")) or V.run(["cmake", "--build", Bd, "--target", "llama-perplexity", "llama-bench", "-j", str(os.cpu_count() or 16)], os.path.join(V.OUT, "build.log")):
        ST["void"].append("build failed"); return None
    B = os.path.join(Bd, "bin"); L = open(os.path.realpath(os.path.join(B, "libggml-hip.so")), "rb").read(); miss = [s for s in SW if s.encode() not in L]; log("built %.0f s, switches missing in the library: %s" % (time.time() - t, miss))
    if miss:
        ST["void"].append("switches missing: %s" % miss)
    return B


def env(B, sw, **k):
    e = V.arm_env(B, "OFF", k); [e.pop(s, None) for s in SW]; e.update(sw); return e


def cap(c, lf, e, t=9000):
    r = subprocess.run([str(x) for x in c], capture_output=True, text=True, errors="replace", env=e, timeout=t)
    with open(os.path.join(V.OUT, lf), "a", encoding="utf-8") as f:
        f.write("$ %s %s\n%s\n%s\n" % (" ".join("%s=%s" % (s, e[s]) for s in SW if s in e), " ".join(map(str, c)), r.stdout[-60000:], r.stderr[-20000:]))
    return r.returncode, r.stdout + r.stderr


def counts(t):
    return {k: int(v) for k, v in re.findall(r"R403_COUNT (.+?): (\d+)", t)}


def check(n, c):
    """the switch must have changed the path it is about"""
    q6h = sum(v for k, v in c.items() if k.startswith("hipblas q6_K")); q6w = c.get("wmma q6_K", 0); wm = sum(v for k, v in c.items() if k.startswith("wmma ")); f16 = sum(v for k, v in c.items() if k.startswith("hipblas q") and k.endswith("fp16"))
    if "fusions off" in n or n.startswith("ub512 again") or n in ("ub512", "ub512, attention tile kernel"):
        ok = q6h > 0 and wm > 0
    elif n in ("ub256", "ub512, Q6_K stays on WMMA"):
        ok = q6h == 0 and q6w > 0
    elif n.startswith("ub256, Q6_K on"):
        ok = q6h > 0 and q6w == 0
    elif "all hipBLAS" in n:
        ok = wm == 0 and q6h > 0
    else:
        ok = q6h > 0 and f16 == 0
    tile = c.get("attention tile, prompt batches", 0) > 0
    return ok and tile == ("tile kernel" in n)


def kld(W, B, m):
    f = os.path.join(HERE, "chat_q35.txt"); bf = os.path.join(W, "ref.bin")
    for ctx, ch in CTX:
        K = {}
        for n, ub, sw in [("REF", 512, REF_SW or {})] + ARMS:
            ref = n == "REF"; cpu = n.startswith("CPU") or (ref and REF_SW is None); dump = os.path.join(W, "dump.bin"); os.path.exists(dump) and os.remove(dump); t0 = time.time()
            c = [V.tool(B, "llama-perplexity"), "-m", m, "-fa", "on", "-f", f, "-c", str(ctx), "-b", "2048", "-ub", str(ub), "--chunks", str(ch), "-ctk", "f16", "-ctv", "f16", "--kl-divergence-base", bf, "-lv", "4"] + (["-dev", "none", "-ngl", "0", "--no-op-offload", "-t", "16"] if cpu else ["-ngl", "99"]) + ([] if ref else ["--kl-divergence"])
            rc, t = cap(c, "kld403.log", env(B, sw, PPL_SPECIAL="1", KLD_DUMP=dump, PPL_FIRST=str(max(ctx // 2, ctx - 8192)))); g = lambda p: (re.findall(p, t) or [None])[-1]  # noqa: E731
            r = {"rc": rc, "s": round(time.time() - t0), "mean": g(r"Mean\s+KLD:\s*(-?[\d.]+ ± +[\d.]+)"), "p99": g(r"99\.0%\s+KLD:\s*([\d.]+)"), "top1": g(r"Same top p:\s*([\d.]+)"), "ln ppl ratio": g(r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:\s*(-?[\d.]+ ± +[\d.]+)"), "calls": counts(t)}; ST["kld"]["%d%s | %s" % (ctx, TAG, n)] = r
            if rc or (not ref and (r["mean"] is None or not check(n, r["calls"]))):
                ST["void"].append("%d %s: %s" % (ctx, n, r))
            if not ref and os.path.exists(dump):
                K[n] = array.array("f"); K[n].frombytes(open(dump, "rb").read()); x, y = K[n], K["ub512"]; df = [(sum(x[i:i + 64]) - sum(y[i:i + 64])) / 64 for i in range(0, min(len(x), len(y)) - 63, 64)]; rng = random.Random(1); bs = sorted(sum(rng.choices(df, k=len(df))) / len(df) for _ in range(2000)); r["minus ub512"] = "%+.6f [%+.6f, %+.6f]" % (sum(df) / len(df), bs[50], bs[1949])
            log("kld", ctx, n, json.dumps(r, ensure_ascii=False)); summary(False)
        os.path.exists(bf) and os.remove(bf)


def bench(B, m, rounds=4):
    A = [a for a in ARMS if a[0] in ("ub512", "ub512 again", "ub256", "ub512, Q6_K stays on WMMA", "ub512, hipBLAS in fp32", "ub512, hipBLAS in bf16")]
    for rd in range(rounds):
        for i in range(len(A)):
            n, ub, sw = A[(i + rd) % len(A)]; rc, t = cap([V.tool(B, "llama-bench"), "-m", m, "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", str(ub), "-p", "4096", "-n", "0", "-r", "2", "-o", "jsonl"], "bench.log", env(B, sw))
            if rc:
                ST["void"].append("bench %s rc %s" % (n, rc))
            ST["bench"].setdefault(n, []).extend(round(json.loads(x)["avg_ts"], 1) for x in t.splitlines() if x.startswith("{"))
    log("bench", ST["bench"])


def summary(p=True):
    L = ["# Row 403: micro-batch 512 against 256 on gfx1151, b13559 %s" % fa.COMMIT, "void: %s" % ST["void"], "", "| context | arm | KLD to the reference | minus ub512 (95% interval) | p99 | same top token | matrix calls |", "|---|---|---|---|---|---|---|"]
    L += ["| %s | %s | %s | %s | %s | %s | %s |" % (*k.split(" | "), r["mean"], r.get("minus ub512"), r["p99"], r["top1"], "; ".join("%s %d" % x for x in r["calls"].items())) for k, r in ST["kld"].items()]
    if ST["bench"]:
        b = S.median(ST["bench"]["ub512"]); L += ["", "Prompt speed, 4,096 tokens, shared runner (indication only, not timing evidence):"] + ["- %s: %.1f tok/s (%+.1f%%) %s" % (n, S.median(v), 100 * (S.median(v) / b - 1), v) for n, v in ST["bench"].items()]
    open(os.path.join(V.OUT, "SUMMARY.md"), "w").write("\n".join(L) + "\n"); json.dump(ST, open(os.path.join(V.OUT, "status.json"), "w"), indent=1)
    if p:
        print("\n".join(L), flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); a = ap.parse_args(); W = os.path.abspath(a.work); V.OUT = os.path.join(W, "out"); os.makedirs(V.OUT, exist_ok=True)
    try:
        B = build(W); repo, rev, fs = fa.HF["q35"]; f, sha, n = fs["q4"]; m = os.path.join(W, "m", f); ok, msg = V.fetch("https://huggingface.co/%s/resolve/%s/%s" % (repo, rev, f), m, sha, n); log("model", msg)
        if not ok:
            ST["void"].append("download")
        elif B:
            bench(B, m); kld(W, B, m)
    except Exception:  # noqa: BLE001
        ST["void"].append(traceback.format_exc()[-1500:])
    summary(); return 0


if __name__ == "__main__":
    sys.exit(main())
