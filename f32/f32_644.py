#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""f32_644.py WORK: how far today's launch and the launch with the released RDNA3 prompt switches are from fp32 arithmetic, for Qwen3.6-35B-A3B, GLM-4.7-Flash and LFM2.5-24B-A2B (UD-Q4_K_XL) on gfx1151.
Same method and same LIMIT as f32_637.py (row 637, Qwen4), fixed before the run: for 8K and for 16K each KLD(k) at most KLD(x) times 1 + the larger of 5% and the distance between x and x2; the reference has to be
closer to itself at micro-batch 512 than a quarter of today's distance. Reference: the published source plus one test-only change (ref.patch), every product of quantized weights in fp32, no fused kernels, no flash
attention, micro-batch 256. Arms: the released library b13656-mix-68a3149 as it is, micro-batch 1,024, flash attention: x, x2 = today, k = all switches, k-NAME = all but one, for the kernels that this model takes.
Public files only, sha256 checked, no token. Result: out/SUMMARY.md, kld.json."""
import concurrent.futures as cf, glob, json, os, re, shutil, sys, tarfile, time, traceback
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = V.log; P = lambda *x: os.path.join(W, "m", *x); DRY = os.environ.get("DRY")
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-68a3149/"
F = [(REL + "app-b13656-mix-68a3149-linux-x64-rocm-gfx1151.tar.gz", "b.tgz", "bbcdac0732b145ba6b15af879453e5ea723c6e12e5be9f1c9c7434147d162425"), (REL + "llama.cpp-source-b13656-mix-68a3149.tar.gz", "s.tgz", "4ef0e2a10f040d89be97d94bb79bbe611e1705ce9b2ddd06a66a32a1552eff91"),
     ("https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz", "rocm.tgz", None)]
MODELS = {"qwen3.6": ("unsloth/Qwen3.6-35B-A3B-MTP-GGUF", "5bc3e238d916f48a861bac2f8a1990a0e9b7e98d", "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", "55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1"),
          "glm4.7-flash": ("unsloth/GLM-4.7-Flash-GGUF", "0d32489ecb9db6d2a4fc93bd27ef01519f95474d", "GLM-4.7-Flash-UD-Q4_K_XL.gguf", "b0d4fbc1211f891b4cfbf2a497160bfe06a49412420068904d426b7a13f4ba7f"),
          "lfm2.5-24b": ("unsloth/LFM2.5-24B-A2B-GGUF", "aacc77834f6aa568c93b4dbd6d295059736be98c", "LFM2.5-24B-A2B-UD-Q4_K_XL.gguf", "a235d23638cc5549cb1ff61da7522c8a7e97f056f27093462a1e56f35aba91d8")}
E0 = {}; NOW = {"m": None}; CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
MARK = {"GGML_HIP_HC_UPMIX": "read of the prompt hyper-connections in one launch", "GGML_HIP_MM_F32_WMMA": "fp32 matrices up to 1,024 rows", "GGML_HIP_FA_256_GROUP": "grouped head-256 prompt attention", "GGML_HIP_MOE_FFN_WMMA": "fused fp16 expert kernels on", "GGML_HIP_GDN_CHUNK16": "gated delta net prompts in chunks", "GGML_HIP_LI_WMMA": "indexer scores of prompts with fp16"}
SW = dict({k: "1" for k in MARK}, GGML_HIP_PROMPT_GFX11="1"); ARMS = {"x": {}, "k": SW, "x2": {}}; ARMS.update({"k-" + k[9:]: {a: b for a, b in SW.items() if a != k} for k in MARK})
REF = {"GGML_HIP_REF_F32": "1", "GGML_CUDA_CUBLAS_COMPUTE_TYPE": "f32", "GGML_HIP_HC_PROMPT_FUSE": "0", "GGML_CUDA_DISABLE_FUSION": "1", "GGML_CUDA_MOE_REDUCE_COL_GRID": "0"}
void, L, K = [], [], {}


def build():
    R = os.path.join(W, "rocm"); os.makedirs(R); t = time.time()
    if V.run(["tar", "xzf", P("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    e = dict(os.environ, ROCM_PATH=R, HIP_PATH=R); D0 = os.path.join(W, "src"); tarfile.open(P("s.tgz")).extractall(D0); D0 = os.path.join(D0, os.listdir(D0)[0]); C = R + "/lib/llvm/bin/clang"; D = os.path.join(W, "build")
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++"]
    for n, c in (("patch", ["patch", "-p1", "-d", D0, "-i", HERE + "/ref.patch"]), ("cmake", ["cmake", "-S", D0, "-B", D] + fl), ("build", ["cmake", "--build", D, "--target", "ggml-hip", "llama-perplexity", "-j", str(os.cpu_count() or 16)])):
        if V.run(c, O + "/%s.log" % n, env=e): void.append(n); return
    d = os.path.join(W, "bins", "ref"); shutil.copytree(D + "/bin", d, symlinks=True); z = open(os.path.realpath(d + "/libggml-hip.so"), "rb").read()
    if b"GGML_HIP_REF_F32" not in z or CLANG not in z: void.append("reference library"); return
    log("reference library built in %.0f s" % (time.time() - t)); return d


def ppl(d, rel, name, c, n, base, env, extra, cmp):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update(E0, **env); e["LD_LIBRARY_PATH"] = d + ":" + rel; lf = "%s/kld_%s_%d_%s.log" % (O, NOW["m"], c, name); t = time.time()
    rc = V.run([d + "/llama-perplexity", "-m", P(MODELS[NOW["m"]][2]), "-f", HERE + "/kld.txt", "-c", str(c), "--chunks", str(n), "--kl-divergence-base", base, "-ngl", "99", "--fit", "off", "-b", "1024", "--threads", "16", "--verbosity", "4"] + (["--kl-divergence"] if cmp else []) + extra, lf, env=e, timeout=4500); s = open(lf, errors="replace").read(); log(c, name, "rc", rc, "%.0f s" % (time.time() - t)); return rc, s


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m", "bins")]
    with cf.ThreadPoolExecutor(5) as ex: R = list(ex.map(lambda f: V.fetch(f[0], P(f[1]), f[2]), F + [("https://huggingface.co/%s/resolve/%s/%s" % m[:3], m[2], m[3]) for m in MODELS.values()]))
    if not all(x[0] for x in R): void.append("download"); return
    d = os.path.join(W, "bins", "rel"); tarfile.open(P("b.tgz")).extractall(d); rel = [p for p, _, f in os.walk(d) if "llama-perplexity" in f][0]; ref = rel if DRY else build()
    if not ref: return
    for m in MODELS: NOW["m"] = m; one(ref, rel); flush()


def one(ref, rel):
    M_ = NOW["m"]; L.extend(["", "## " + M_, "", "| contexts | arm | KLD to fp32 | standard error | against today | largest | same top token |", "|---|---|---|---|---|---|---|"])
    for c, n in ((8192, 4), (16384, 2)):
        base = os.path.join(W, "base%d.bin" % c); ra = ["--flash-attn", "off", "-ub", "256"]
        rc, s = ppl(ref, rel, "ref", c, n, base, REF, ra, False)
        if rc or not os.path.exists(base) or os.path.getsize(base) < 10**6 and not DRY: void.append("reference %d" % c); continue
        if any(m in s for m in MARK.values()): void.append("reference %d uses a fused kernel" % c)
        arms = dict(ARMS); names = ["ref512", "x", "k"]
        for a in names:
            rc, s = ppl(ref, rel, a, c, n, base, REF, ["--flash-attn", "off", "-ub", "512"], True) if a == "ref512" else ppl(rel, rel, a, c, n, base, ARMS[a], ["--flash-attn", "on", "-ub", "1024"], True)
            m = re.search(r"Mean\s+KLD:\s+([-\d.]+)\s*±\s*([\d.]+)", s); mx = re.search(r"Maximum KLD:\s+([-\d.]+)", s); top = re.search(r"Same top p:\s+([\d.]+)", s); ch = re.findall(r"^\s*(\d+)\s+[\d.]+ ±\s+[\d.]+\s+[-\d.]+ ±\s+[\d.]+\s+([-\d.]+) ±", s, re.M)
            if rc or not m: void.append("%s at %d: rc %s" % (a, c, rc)); continue
            K["%s %d %s" % (M_, c, a)] = {"kld": float(m[1]), "se": float(m[2]), "chunks": [float(z) for _, z in ch]}
            if a != "ref512":
                got = {k for k, t in MARK.items() if t in s}
                if a == "k":
                    taken = got; names += ["x2"] + (["k-" + k[9:] for k in MARK if k in got] if len(got) > 1 else []); L.append("| kernels taken: %s | | | | | | |" % (", ".join(sorted(k[9:] for k in got)) or "none"))
                want = set() if a in ("x", "x2") else taken if a == "k" else taken - {"GGML_HIP_" + a[2:]}
                if got != want: void.append("%s, %s at %d: kernels %s" % (M_, a, c, sorted(got ^ want)))
            x = K.get("%s %d x" % (M_, c), {}).get("kld"); L.append("| %d x %d | %s | %.5f | %.5f | %s | %s | %s |" % (n, c, a, float(m[1]), float(m[2]), "" if not x or a == "ref512" else "%.3f" % (float(m[1]) / x), mx[1] if mx else "", top[1] if top else "")); flush()
        os.remove(base)


def judge():
    V_ = ["", "## Verdict"]
    for M_ in MODELS:
        fail = []; none = False
        for c in (8192, 16384):
            g = lambda a: K.get("%s %d %s" % (M_, c, a), {}).get("kld")
            if None in (g("x"), g("x2"), g("k"), g("ref512")): V_.append("- %s %d: incomplete" % (M_, c)); fail.append(c); continue
            lim = 1 + max(0.05, abs(g("x2") / g("x") - 1)); r = g("k") / g("x"); sound = g("ref512") <= 0.25 * g("x"); none = none or g("k") == g("x")
            V_.append("- %s %d: today %.5f, with the switches %.5f = %.3f, limit %.3f: %s (reference against itself: %.5f)" % (M_, c, g("x"), g("k"), r, lim, "NO RESULT, reference not sound" if not sound else "PASS" if r <= lim else "FAIL", g("ref512")))
            if not sound or r > lim: fail.append(c)
            if r > lim: V_.append("  - under the limit without: %s" % ([a[2:] for a in ("k-" + k[9:] for k in MARK) if g(a) is not None and g(a) / g("x") <= lim] or "no single switch"))
        V_.append("- **%s: %s**" % (M_, "takes no kernel" if none else "FAIL or no result" if fail else "PASS at both lengths"))
    return V_


def flush(end=()):
    open(O + "/SUMMARY.md", "w").write("\n".join(["# Row 644: three MoE models on gfx1151, distance to fp32 arithmetic with and without the released prompt switches", "void: %s" % void, ""] + L + list(end)) + "\n"); json.dump(K, open(O + "/kld.json", "w"), indent=1)


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-700:])
    finally: flush(judge()); print(open(O + "/SUMMARY.md").read(), flush=True)
