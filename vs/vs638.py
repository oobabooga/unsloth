#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""vs638.py WORK: Inkling-2-Mini UD-Q4_K_XL on one Strix Halo machine, one job: ours and Strata, each launched as its own program launches it.
Arms, all started fresh in every round, order rotated:
  U       the released package b13656-mix-68a3149 with the launch that Studio's main plans on this machine
  K0      the published source of that release plus pin.patch (rows 635 and 638), same launch, no switch on
  K       K0 with GGML_HIP_FA_128_BANDED, GGML_HIP_MOE_FFN_SITU, GGML_HIP_MM_F32_WMMA (needs GGML_HIP_PROMPT_GFX11 on RDNA3) and LLAMA_INKLING_BANDED_CAUSAL_SEQS
  S_best  Strata v0.2.41, its own installer and its own default launch
Cells: 8K and 32K prompts (whole prompt read, client clock), writing 256 tokens of new text, after 16K, and a short chat.
Fixed before the run: "level" with Strata means the ratio of medians K / S_best between 0.97 and 1.03, else ahead or behind with the factor. Checks: K0 writes the texts of U, K engages both new
kernels, K0 none, op tests and the window test pass. Result in two files: CHECKS.md (no speeds) and SPEEDS.md.
Public files only, sha256 checked, no token."""
import concurrent.futures as cf, glob, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback
import xe, vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = xe.log; DRY = os.environ.get("DRY638")
ROUNDS = int(os.environ.get("ROUNDS", "3")); STUDIO = "0e919ddea26be1138f71d247a76a9796207424dc"; xe.STRATA_VER = "v0.2.41"
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-68a3149/"
PKG = ("app-b13656-mix-68a3149-linux-x64-rocm-gfx1151.tar.gz", "bbcdac0732b145ba6b15af879453e5ea723c6e12e5be9f1c9c7434147d162425"); SRC = ("llama.cpp-source-b13656-mix-68a3149.tar.gz", "4ef0e2a10f040d89be97d94bb79bbe611e1705ce9b2ddd06a66a32a1552eff91")
ROCM = "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz"; CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
SW = {k: "1" for k in ("GGML_HIP_FA_128_BANDED", "GGML_HIP_MOE_FFN_SITU", "GGML_HIP_PROMPT_GFX11", "GGML_HIP_MM_F32_WMMA", "LLAMA_INKLING_BANDED_CAUSAL_SEQS")}
FA, EX = "relative bias, 3 heads per block", "expert kernels on (GGML_HIP_MOE_FFN_SITU"
void, bad, C, S = [], [], [], []; dl = lambda n: os.path.join(W, "dl", n)


def build(bins):
    R = os.path.join(W, "rocm"); os.makedirs(R); t = time.time()
    if V.run(["tar", "xzf", dl("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    e = dict(os.environ, ROCM_PATH=R, HIP_PATH=R); D0 = os.path.join(W, "src"); tarfile.open(dl(SRC[0])).extractall(D0); D0 = os.path.join(D0, os.listdir(D0)[0]); c = R + "/lib/llvm/bin/clang"; D = os.path.join(W, "build")
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + c, "-DCMAKE_CXX_COMPILER=" + c + "++", "-DCMAKE_HIP_COMPILER=" + c + "++"]
    for n, cmd in (("patch", ["patch", "-p1", "-d", D0, "-i", HERE + "/pin.patch"]), ("cmake", ["cmake", "-S", D0, "-B", D] + fl), ("build", ["cmake", "--build", D, "--target", "ggml-hip", "llama-server", "test-backend-ops", "test-flash-attn-window", "-j", str(os.cpu_count() or 16)])):
        if V.run(cmd, O + "/%s.log" % n, env=e): void.append(n); return
    d = os.path.join(W, "bins", "k"); shutil.copytree(D + "/bin", d, symlinks=True); z = open(os.path.realpath(d + "/libggml-hip.so"), "rb").read(); bins["k"] = d
    if CLANG not in z: void.append("not the release compiler")
    C.append("- built in %.0f s, library %.1f MiB, all switches in it: %s" % (time.time() - t, len(z) / 2**20, all(k.encode() in z for k in SW if k.startswith("GGML"))))


def tests(bins):
    e0 = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e0["LD_LIBRARY_PATH"] = bins["k"] + ":" + bins["u"]
    for n, on, exe, op in (("banded", 1, "test-backend-ops", "FLASH_ATTN_EXT_BANDED"), ("situ off", 0, "test-backend-ops", "MOE_FFN_SITU"), ("situ", 1, "test-backend-ops", "MOE_FFN_SITU"), ("routed products", 1, "test-backend-ops", "MUL_MAT_ID"), ("window off", 0, "test-flash-attn-window", None), ("window", 1, "test-flash-attn-window", None)):
        lf = "%s/t_%s.log" % (O, n.replace(" ", "_")); rc = V.run([os.path.join(bins["k"], exe)] + (["test", "-b", "ROCm0", "-o", op] if op else ["--device", "ROCm0"]), lf, env=dict(e0, **(SW if on else {})), timeout=1800); t = open(lf, errors="replace").read()
        r = re.findall(r"\d+/\d+ tests passed|\d+ run, \d+ failed", t); mk = (FA in t, EX in t); want = {"banded": (True, False), "situ": (False, True), "window": (True, False)}.get(n, (False, False))
        C.append("- %s: rc %d, %s, new kernels in the log: attention %s, experts %s" % (n, rc, r[-1] if r else "no result", *mk))
        if rc: bad.append("test " + n)
        if mk != want: void.append("test %s: kernels %s" % (n, mk))


def main():
    xe.load_shas(); os.makedirs(O, exist_ok=True); [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("dl", "bins")]; bins = {}; mj, _ = xe.model_jobs(W, ["ink"], True)
    with cf.ThreadPoolExecutor(6) as ex:
        F = [ex.submit(V.fetch, REL + n, dl(n), s) for n, s in (PKG, SRC)] + [ex.submit(V.fetch, ROCM, dl("rocm.tgz"), None)]; M = [ex.submit(xe.fetch, *j) for j in mj]; cap = ex.submit(xe.capture_python, W, O); si = ex.submit(xe.strata_install, W, O)
        if not all(f.result()[0] for f in F): void.append("download"); return
        for f in M: log(f.result())
        py, gpu = cap.result(); cli = si.result()
    bins["u"] = xe.unpack(dl(PKG[0]), os.path.join(W, "bins", "u")); out = xe.probe("u", bins["u"], O)
    if not xe.has_gpu(out): void.append("the package sees no GPU"); return
    build(bins)
    if "k" not in bins: return
    tests(bins); flush()
    src = os.path.join(W, "unsloth")
    if not DRY: subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800); subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO], check=True, timeout=600)
    mp = os.path.join(W, "m", "ink", "Inkling-2-Mini-UD-Q4_K_XL.gguf"); j = os.path.join(O, "studio_plan.json"); e = xe.env_for(bins["u"]); e["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"), "--fakebin", os.path.join(bins["u"], "llama-server"), "--model", mp, "--ctx", "0", "--spec", "auto", "--label", "ink", "--out-json", j], capture_output=True, text=True, env=e, timeout=900, errors="replace")
    open(O + "/studio_plan.log", "w").write(r.stdout + r.stderr); rj = json.load(open(j)) if r.returncode == 0 and os.path.exists(j) else {}
    if not rj.get("argv"): void.append("no Studio launch"); return
    argv = xe.clean(rj["argv"], os.path.dirname(mp)); env = {k: v for k, v in (rj.get("env_added") or {}).items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_"))}
    C.append("- Studio %s (ROCm torch sees the GPU: %s) plans: `%s`, environment %s" % (STUDIO[:9], gpu, " ".join(x if "/" not in x else os.path.basename(x) for x in argv), env))
    if "--threads" not in argv: argv += ["--threads", "16"]
    lj = xe.strata_setup(W, O, "ink", cli)
    if not lj: void.append("Strata did not start"); return
    arm = lambda n, b, sw: {"name": n, "cmd": [os.path.join(bins[b], "llama-server"), "-m", mp, "--host", "127.0.0.1", "--port", str(xe.PORT)] + argv, "port": xe.PORT, "ready_s": 1200, "extra_body": xe.EX, "env": dict(env, LD_LIBRARY_PATH=bins[b] + ":" + bins["u"], **sw), "files": [mp], "studio_warm": True}
    arms = [arm("U", "u", {}), arm("K", "k", SW), xe.strata_arm(W, O, "ink", lj), arm("K0", "k", {})]; sc = json.load(open(lj)); C.append("- Strata %s starts: %s" % (xe.STRATA_VER, {k: sc.get(k) for k in ("args_written", "drafting", "parallel", "backend")}))
    pp = os.path.join(O, "plan.json"); json.dump({"prompts": HERE + "/prompts.json", "rounds": ROUNDS, "groups": [{"name": "ink", "arms": arms}], "scens": ["pp8k", "pp32k", "d0", "d16k", "chat"], "mem": "amdgpu", "idle_mib": 10**9}, open(pp, "w"), indent=1); flush()
    log("bench rc", subprocess.call([sys.executable, "-X", "utf8", "-u", HERE + "/h8bench.py", "run", pp, O + "/bench"])); judge(O + "/bench/ink", [a["name"] for a in arms])


def judge(d, names):
    R = [json.loads(l) for l in open(d + "/rows.jsonl")]; ok = [r for r in R if r["status"] == "ok"]; err = [r for r in R if r["status"] not in ("ok", "peak")]
    if err: void.append("%d failed requests or starts: %s" % (len(err), sorted({(r["arm"], r["status"]) for r in err})))
    T = {(r["scen"], r["round"], r.get("turn"), r["arm"]): r["sha"] for r in ok}; q = [k for k in T if k[3] == "U"]; same = {a: sum(T.get(k[:3] + (a,)) == T[k] for k in q) for a in ("K0", "K")}
    C.append("- texts equal to today's release: switches off %d of %d, on %d of %d" % (same["K0"], len(q), same["K"], len(q)))
    if same["K0"] != len(q): bad.append("switches off, but other texts than today")
    for a, want in (("U", (0, 0)), ("K0", (0, 0)), ("K", (1, 1))):
        t = open("%s/srv_%s_r0.log" % (d, a), errors="replace").read(); mk = (int(FA in t), int(EX in t)); b = re.findall(r"(ROCm0|ROCm_Host) compute buffer size = *([\d.]+) MiB", t); C.append("- %s: new kernels %s, compute buffers of the model %s" % (a, mk, b[:2]))
        if mk != want: void.append("%s: kernels %s" % (a, mk))
    v = {(s, a): [x for x in (r.get("pp") if s.startswith("pp") else r.get("dec") for r in ok if r["scen"] == s and r["arm"] == a) if x] for s in ("pp8k", "pp32k", "d0", "d16k", "chat") for a in names}; m = {k: st.median(x) if x else None for k, x in v.items()}
    npr = {(s, a): sorted({r.get("n_prompt") or r.get("npr") for r in ok if r["scen"] == s and r["arm"] == a}, key=str) for s in ("pp8k", "pp32k") for a in names}; S.append("prompt tokens: %s" % {"%s %s" % k: x for k, x in npr.items()})
    S.extend(["", "| tok/s, client clock, median (range) | today U | with rows 635 + 638 K | Strata | switches off K0 | K / U | K / Strata |", "|---|---|---|---|---|---|---|"])
    for s, n in (("pp8k", "8K prompt"), ("pp32k", "32K prompt"), ("d0", "writing, new text"), ("d16k", "writing after 16K"), ("chat", "writing, chat")):
        if any(m[(s, a)] is None or len(v[(s, a)]) < ROUNDS for a in names): void.append("cell " + s); continue
        S.append("| %s | " % n + " | ".join("%.1f (%.1f to %.1f)" % (m[(s, a)], min(v[(s, a)]), max(v[(s, a)])) for a in ("U", "K", "S_best", "K0")) + " | %.3f | %.3f |" % (m[(s, "K")] / m[(s, "U")], m[(s, "K")] / m[(s, "S_best")]))
    tt = {a: st.median(r["ttft"] for r in ok if r["scen"] == "chat" and r["arm"] == a) for a in names}; pk = {a: max([r.get("vram_mib") or 0 for r in R if r["status"] == "peak" and r["arm"] == a] or [0]) for a in names}
    S.append("- first word of a chat turn, s: %s" % {a: round(x, 3) for a, x in tt.items()}); S.append("- peak memory, MiB (contexts differ: ours as Studio plans it, Strata 128K): %s" % pk)
    if all(m.get((s, a)) for s in ("pp8k", "pp32k") for a in ("K", "S_best")):
        w = lambda r: "level" if 0.97 <= r <= 1.03 else ("ahead" if r > 1 else "behind") + " %.2fx" % max(r, 1 / r); S.append("- against Strata: " + ", ".join("%s %s" % (n, w(m[(s, "K")] / m[(s, "S_best")])) for s, n in (("pp8k", "8K"), ("pp32k", "32K"), ("d0", "new text"), ("d16k", "after 16K"), ("chat", "chat"))))


def flush():
    open(O + "/CHECKS.md", "w").write("\n".join(["# Inkling 2 on gfx1151, ours and Strata in one job: checks, no speeds here", "void: %s" % void, "failed: %s" % bad, ""] + C) + "\n")
    if S: open(O + "/SPEEDS.md", "w").write("\n".join(["# Inkling-2-Mini UD-Q4_K_XL, one gfx1151 machine, one job, %d rounds" % ROUNDS, "void: %s" % void, "failed: %s" % bad, ""] + S) + "\n")


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-700:])
    finally: flush(); print(open(O + "/CHECKS.md").read(), flush=True)
