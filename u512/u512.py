#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""u512.py WORK: Inkling-2-Mini UD-Q4_K_XL on one Strix Halo machine at a micro-batch of 512, Studio's step on machines with less memory for the card.
One build (the published source of b13656-mix-68a3149 plus pin.patch, rows 635 and 638), Studio's own launch with --ubatch-size 512, arms by environment only, 3 fresh starts each, order rotated:
  K0, K0b  no switch (K0b = the same again, for the noise)
  K4       GGML_HIP_FA_128_BANDED, GGML_HIP_MOE_FFN_SITU, GGML_HIP_PROMPT_GFX11, GGML_HIP_MM_F32_WMMA
  K        K4 and LLAMA_INKLING_BANDED_CAUSAL_SEQS (no mask with several slots)
Fixed before the run: PASS when K is at least 1.05x at 8K and 1.10x at 32K, writing at least 0.99 per cell plus the spread of K0b, and K writes the texts of K4 in every reply that is not empty.
Public files only, sha256 checked, no token."""
import concurrent.futures as cf, glob, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback
import xe, vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = xe.log; DRY = os.environ.get("DRY638")
ROUNDS = int(os.environ.get("ROUNDS", "3")); STUDIO = "0a895c4fbc4bb91664cb97c6c6db8849b78cbb60"
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-68a3149/"
PKG = ("app-b13656-mix-68a3149-linux-x64-rocm-gfx1151.tar.gz", "bbcdac0732b145ba6b15af879453e5ea723c6e12e5be9f1c9c7434147d162425"); SRC = ("llama.cpp-source-b13656-mix-68a3149.tar.gz", "4ef0e2a10f040d89be97d94bb79bbe611e1705ce9b2ddd06a66a32a1552eff91")
ROCM = "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz"; CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
SW = {k: "1" for k in ("GGML_HIP_FA_128_BANDED", "GGML_HIP_MOE_FFN_SITU", "GGML_HIP_PROMPT_GFX11", "GGML_HIP_MM_F32_WMMA", "LLAMA_INKLING_BANDED_CAUSAL_SEQS")}; SW4 = {k: v for k, v in SW.items() if k.startswith("GGML")}; NM = ("K0", "K0b", "K4", "K")
FA, EX = "relative bias, 3 heads per block", "expert kernels on (GGML_HIP_MOE_FFN_SITU"
void, bad, C, S = [], [], [], []; dl = lambda n: os.path.join(W, "dl", n)


def build(bins):
    R = os.path.join(W, "rocm"); os.makedirs(R); t = time.time()
    if V.run(["tar", "xzf", dl("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    e = dict(os.environ, ROCM_PATH=R, HIP_PATH=R); D0 = os.path.join(W, "src"); tarfile.open(dl(SRC[0])).extractall(D0); D0 = os.path.join(D0, os.listdir(D0)[0]); c = R + "/lib/llvm/bin/clang"; D = os.path.join(W, "build")
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + c, "-DCMAKE_CXX_COMPILER=" + c + "++", "-DCMAKE_HIP_COMPILER=" + c + "++"]
    for n, cmd in (("patch", ["patch", "-p1", "-d", D0, "-i", HERE + "/pin.patch"]), ("cmake", ["cmake", "-S", D0, "-B", D] + fl), ("build", ["cmake", "--build", D, "--target", "ggml-hip", "llama-server", "-j", str(os.cpu_count() or 16)])):
        if V.run(cmd, O + "/%s.log" % n, env=e): void.append(n); return
    d = os.path.join(W, "bins", "k"); shutil.copytree(D + "/bin", d, symlinks=True); z = open(os.path.realpath(d + "/libggml-hip.so"), "rb").read(); bins["k"] = d
    if CLANG not in z: void.append("not the release compiler")
    C.append("- built in %.0f s, library %.1f MiB, all switches in it: %s" % (time.time() - t, len(z) / 2**20, all(k.encode() in z for k in SW if k.startswith("GGML"))))


def main():
    xe.load_shas(); os.makedirs(O, exist_ok=True); [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("dl", "bins")]; bins = {}; mj, _ = xe.model_jobs(W, ["ink"], False)
    with cf.ThreadPoolExecutor(6) as ex:
        F = [ex.submit(V.fetch, REL + n, dl(n), s) for n, s in (PKG, SRC)] + [ex.submit(V.fetch, ROCM, dl("rocm.tgz"), None)]; M = [ex.submit(xe.fetch, *j) for j in mj]; cap = ex.submit(xe.capture_python, W, O)
        if not all(f.result()[0] for f in F): void.append("download"); return
        for f in M: log(f.result())
        py, gpu = cap.result()
    bins["u"] = xe.unpack(dl(PKG[0]), os.path.join(W, "bins", "u")); out = xe.probe("u", bins["u"], O)
    if not xe.has_gpu(out): void.append("the package sees no GPU"); return
    build(bins)
    if "k" not in bins: return
    flush()
    src = os.path.join(W, "unsloth")
    if not DRY: subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800); subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO], check=True, timeout=600)
    mp = os.path.join(W, "m", "ink", "Inkling-2-Mini-UD-Q4_K_XL.gguf"); j = os.path.join(O, "studio_plan.json"); e = xe.env_for(bins["u"]); e["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"), "--fakebin", os.path.join(bins["u"], "llama-server"), "--model", mp, "--ctx", "0", "--spec", "auto", "--label", "ink", "--out-json", j], capture_output=True, text=True, env=e, timeout=900, errors="replace")
    open(O + "/studio_plan.log", "w").write(r.stdout + r.stderr); rj = json.load(open(j)) if r.returncode == 0 and os.path.exists(j) else {}
    if not rj.get("argv"): void.append("no Studio launch"); return
    argv = xe.clean(rj["argv"], os.path.dirname(mp)); env = {k: v for k, v in (rj.get("env_added") or {}).items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_"))}
    C.append("- Studio %s (ROCm torch sees the GPU: %s) plans: `%s`, environment %s" % (STUDIO[:9], gpu, " ".join(x if "/" not in x else os.path.basename(x) for x in argv), env))
    if "--threads" not in argv: argv += ["--threads", "16"]
    if "--ubatch-size" not in argv: argv += ["--ubatch-size", "512"]
    argv[argv.index("--ubatch-size") + 1] = "512"; C.append("- every arm runs with --ubatch-size 512")
    arm = lambda n, b, sw: {"name": n, "cmd": [os.path.join(bins[b], "llama-server"), "-m", mp, "--host", "127.0.0.1", "--port", str(xe.PORT)] + argv, "port": xe.PORT, "ready_s": 1200, "extra_body": xe.EX, "env": dict(env, LD_LIBRARY_PATH=bins[b] + ":" + bins["u"], **sw), "files": [mp], "studio_warm": True}
    arms = [arm("K0", "k", {}), arm("K", "k", SW), arm("K4", "k", SW4), arm("K0b", "k", {})]
    pp = os.path.join(O, "plan.json"); json.dump({"prompts": HERE + "/prompts.json", "rounds": ROUNDS, "groups": [{"name": "ink", "arms": arms}], "scens": ["pp8k", "pp32k", "d0", "d16k"], "mem": "amdgpu", "idle_mib": 10**9}, open(pp, "w"), indent=1); flush()
    log("bench rc", subprocess.call([sys.executable, "-X", "utf8", "-u", HERE + "/h8bench.py", "run", pp, O + "/bench"])); judge(O + "/bench/ink", [a["name"] for a in arms])


def judge(d, names):
    R = [json.loads(l) for l in open(d + "/rows.jsonl")]; ok = [r for r in R if r["status"] == "ok"]; err = [r for r in R if r["status"] not in ("ok", "peak")]
    if err: void.append("%d failed requests or starts: %s" % (len(err), sorted({(r["arm"], r["status"]) for r in err})))
    T = {(r["scen"], r["round"], r["arm"]): (r["sha"], bool(r.get("text"))) for r in ok}; full = [k for k in T if k[2] == "K4" and T[k][1]]; same = sum(T.get(k[:2] + ("K",)) == T[k] for k in full); C.append("- replies that are not empty: K writes the text of K4 in %d of %d" % (same, len(full)))
    if not full or same != len(full): bad.append("K and K4 write other texts")
    for a in NM:
        for r in range(ROUNDS):
            t = open("%s/srv_%s_r%d.log" % (d, a, r), errors="replace").read(); mk = (int(FA in t), int(EX in t))
            if mk != ((1, 1) if a in ("K", "K4") else (0, 0)): void.append("%s round %d: kernels %s" % (a, r, mk))
            if not r: S.append("- %s: %s, compute buffers %s, at the end %s" % (a, re.findall(r"n_ubatch += *\d+", t)[:1], [(x, float(y)) for x, y in re.findall(r"(ROCm0|ROCm_Host) compute buffer size = *([\d.]+) MiB", t)][:2], re.findall(r"ROCm0 .*?\| *(\d+ = *\d+)", t)[-1:]))
    v = {(s, a): [x for x in (r.get("pp") if s.startswith("pp") else r.get("dec") for r in ok if r["scen"] == s and r["arm"] == a) if x] for s in ("pp8k", "pp32k", "d0", "d16k") for a in NM}; m = {k: st.median(x) if x else None for k, x in v.items()}
    S.extend(["", "| tok/s, client clock, median (range) | today K0 | today again K0b | four switches K4 | all five K | K / today |", "|---|---|---|---|---|---|"]); q = {}
    for s, n in (("pp8k", "8K prompt"), ("pp32k", "32K prompt"), ("d0", "writing, new text"), ("d16k", "writing after 16K")):
        if any(len(v[(s, a)]) < ROUNDS for a in NM): void.append("cell " + s); continue
        b = (m[(s, "K0")] + m[(s, "K0b")]) / 2; q[s] = (m[(s, "K")] / b, abs(m[(s, "K0b")] / m[(s, "K0")] - 1)); S.append("| %s | " % n + " | ".join("%.1f (%.1f to %.1f)" % (m[(s, a)], min(v[(s, a)]), max(v[(s, a)])) for a in NM) + " | %.3f |" % q[s][0])
    if len(q) == 4 and not void: S.append("- **%s**" % ("PASS" if q["pp8k"][0] >= 1.05 and q["pp32k"][0] >= 1.10 and all(q[s][0] >= 0.99 - q[s][1] for s in ("d0", "d16k")) and not bad else "FAIL"))


def flush():
    open(O + "/CHECKS.md", "w").write("\n".join(["# Inkling 2 on gfx1151 at a micro-batch of 512: checks", "void: %s" % void, "failed: %s" % bad, ""] + C) + "\n")
    if S: open(O + "/SPEEDS.md", "w").write("\n".join(["# Inkling-2-Mini UD-Q4_K_XL, one gfx1151 machine, one job, %d rounds" % ROUNDS, "void: %s" % void, "failed: %s" % bad, ""] + S) + "\n")


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-700:])
    finally: flush(); print(open(O + "/CHECKS.md").read(), flush=True)
