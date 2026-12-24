#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""own638.py WORK: rows 635 and 638 in a new form that leaves every existing ROCm kernel as it is: tests, and the speed of Inkling 2 against the form measured before.
One source (the published b13656-mix-852f67f), built three times in one job with the release compiler:
  p   as published        n   pin.patch, the new form (kernels in files of their own, the expert kernel with an optional argument)        o   old.patch, the form measured so far
The libraries of p and n for gfx1151 and gfx1201 are kept: their machine code is compared kernel by kernel afterwards (no card needed).
Fixed before the run:
  TESTS  every list of n passes to its end with the switches off and on, and each switch engages its own kernel and no other
  SPEED  Inkling-2-Mini UD-Q4_K_XL, Studio's own launch, 4 rounds, fresh server, order rotated, medians, server clock. P = p without switches, O and N = the five switches.
         PASS when N is at least 0.985 of O in each of four cells (8K and 32K prompt, new text, after 16K) and writes O's text in every reply that is not empty, and N is at least 1.5x of P at 8K and 1.8x at 32K
Forecast: N / O 1.00 (0.99 to 1.01), equal texts; N / P 2.0 at 8K and 2.5 at 32K.
Public files only, sha256 checked, no token."""
import concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback
import xe, vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = xe.log; DRY = os.environ.get("DRY638")
ROUNDS = int(os.environ.get("ROUNDS", "4")); STUDIO = "0a895c4fbc4bb91664cb97c6c6db8849b78cbb60"
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-852f67f/"
PKG = ("app-b13656-mix-852f67f-linux-x64-rocm-gfx1151.tar.gz", "5aa63e61c34433f0e1b88c9f57748bcf8f33877193ffdd6a0574a2f33669f55f"); SRC = ("llama.cpp-source-b13656-mix-852f67f.tar.gz", "0359c40da3178c90882190a338a4721f06010beaee6e723cf98af24d6bdba358")
ROCM = "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz"; CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
MODELS = {"ink": "Inkling-2-Mini-UD-Q4_K_XL.gguf"}; NM = ("P", "O", "N"); SC = (("pp8k", "8K prompt"), ("pp32k", "32K prompt"), ("d0", "writing, new text"), ("d16k", "writing after 16K"))
SW = {k: "1" for k in ("GGML_HIP_FA_128_BANDED", "GGML_HIP_MOE_FFN_SITU", "GGML_HIP_PROMPT_GFX11", "GGML_HIP_MM_F32_WMMA", "LLAMA_INKLING_BANDED_CAUSAL_SEQS")}; SWG = {k: v for k, v in SW.items() if k.startswith("GGML")}
NEW = (b"GGML_HIP_FA_128_BANDED", b"GGML_HIP_MOE_FFN_SITU", b"GGML_HIP_FA_SKIP_MASKED"); HAS = {"p": [False] * 3, "n": [True, True, False], "o": [True] * 3}; MK = ("relative bias, 3 heads per block", "expert kernels on (GGML_HIP_MOE_FFN_SITU", "expert kernels on (GGML_HIP_MOE_FFN_WMMA")
void, bad, C, S = [], [], [], []; dl = lambda n: os.path.join(W, "dl", n)


def build(bins):
    R = os.path.join(W, "rocm"); os.makedirs(R)
    if V.run(["tar", "xzf", dl("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    e = dict(os.environ, ROCM_PATH=R, HIP_PATH=R); D0 = os.path.join(W, "src"); tarfile.open(dl(SRC[0])).extractall(D0); D0 = os.path.join(D0, os.listdir(D0)[0]); c = R + "/lib/llvm/bin/clang"
    fl = lambda gpu: ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DGPU_TARGETS=" + gpu, "-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + c, "-DCMAKE_CXX_COMPILER=" + c + "++", "-DCMAKE_HIP_COMPILER=" + c + "++"]
    steps = {"p": [], "n": [["patch", "-p1", "-d", D0, "-i", HERE + "/pin.patch"]], "o": [["patch", "-R", "-p1", "-d", D0, "-i", HERE + "/pin.patch"], ["patch", "-p1", "-d", D0, "-i", HERE + "/old.patch"]]}
    for b in ("p", "n", "o"):
        for k, x in enumerate(steps[b]):
            if V.run(x, O + "/patch_%s%d.log" % (b, k), env=e): void.append("patch " + b); return
        for gpu in ("gfx1151", "gfx1201"):
            if gpu == "gfx1201" and b == "o": continue
            tg = ["ggml-hip"] + (["llama-server"] if gpu == "gfx1151" else []) + (["test-backend-ops", "test-flash-attn-window"] if gpu == "gfx1151" and b == "n" else [])
            D = os.path.join(W, "build_" + gpu); t = time.time(); n = "%s_%s" % (b, gpu)
            if V.run(["cmake", "-S", D0, "-B", D] + fl(gpu), O + "/cmake_%s.log" % n, env=e) or V.run(["cmake", "--build", D, "--target"] + tg + ["-j", str(os.cpu_count() or 16)], O + "/build_%s.log" % n, env=e):
                (void if gpu == "gfx1151" else C).append("- no build " + n); continue
            l = os.path.realpath(D + "/bin/libggml-hip.so"); z = open(l, "rb").read(); has = [k in z for k in NEW]
            if has != HAS[b] or CLANG not in z: void.append("library %s: switches %s, release compiler %s" % (n, has, CLANG in z))
            C.append("- %s: built in %.0f s, library %.1f MiB, sha256 %s, switches in it (attention, experts, skipped cells): %s" % (n, time.time() - t, len(z) / 2**20, hashlib.sha256(z).hexdigest()[:16], has)); flush()
            if gpu == "gfx1151": d = os.path.join(W, "bins", b); shutil.copytree(D + "/bin", d, symlinks=True); bins[b] = d
            if b != "o": subprocess.run(["xz", "-T0", "-3", "-c", l], stdout=open(O + "/libggml-hip_%s_%s.so.xz" % (gpu, b), "wb"), check=False)


def tests(bins):
    e0 = xe.env_for(bins["u"]); e0["LD_LIBRARY_PATH"] = bins["n"] + ":" + bins["u"]; W4 = dict(SWG, GGML_HIP_MOE_FFN_WMMA="1")
    for n, op, sw, want in (("situ off", "MOE_FFN_SITU", {}, (0, 0, 0)), ("situ on", "MOE_FFN_SITU", SWG, (0, 1, 0)), ("banded off", "FLASH_ATTN_EXT_BANDED", {}, (0, 0, 0)), ("banded on", "FLASH_ATTN_EXT_BANDED", SWG, (1, 0, 0)),
                            ("routed products on", "MUL_MAT_ID", W4, None), ("window off", None, {}, (0, 0, 0)), ("window on", None, SWG, (1, 0, 0))):
        lf = "%s/t_%s.log" % (O, n.replace(" ", "_")); t0 = time.time(); rc = V.run([os.path.join(bins["n"], "test-backend-ops" if op else "test-flash-attn-window")] + (["test", "-b", "ROCm0", "-o", op] if op else ["--device", "ROCm0"]), lf, env=dict(e0, **sw), timeout=3000); t = open(lf, errors="replace").read()
        q = re.findall(r"(\d+)/(\d+) tests passed|(\d+) run, (\d+) failed", t); mk = tuple(int(m in t) for m in MK); a = q[-1] if q else ("", "", "", ""); ok = rc == 0 and ((a[0] and a[0] == a[1]) or (a[2] and int(a[2]) > 0 and a[3] == "0")) and (want is None or mk == want)
        C.append("- %s: rc %d, %s, kernels in the log (attention, experts, experts of the other models) %s, %.0f s%s" % (n, rc, "/".join(x for x in a if x) or "no result", mk, time.time() - t0, "" if ok else "  **FAIL**"))
        if not ok: bad.append("test " + n)
        flush()


def main():
    xe.load_shas(); os.makedirs(O, exist_ok=True); [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("dl", "bins")]; bins = {}; mj, _ = xe.model_jobs(W, list(MODELS), False)
    with cf.ThreadPoolExecutor(6) as ex:
        F = [ex.submit(V.fetch, REL + n, dl(n), s) for n, s in (PKG, SRC)] + [ex.submit(V.fetch, ROCM, dl("rocm.tgz"), None)]; M = [ex.submit(xe.fetch, *j) for j in mj]; cap = ex.submit(xe.capture_python, W, O)
        if not all(f.result()[0] for f in F): void.append("download"); return
        for f in M: log(f.result())
        py, gpu = cap.result()
    bins["u"] = xe.unpack(dl(PKG[0]), os.path.join(W, "bins", "u")); out = xe.probe("u", bins["u"], O)
    if not xe.has_gpu(out): void.append("the package sees no GPU"); return
    build(bins)
    if len({"p", "n", "o"} & set(bins)) < 3: return
    tests(bins)
    flush()
    src = os.path.join(W, "unsloth")
    if not DRY: subprocess.run(["git", "clone", "-q", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800); subprocess.run(["git", "-C", src, "checkout", "-q", STUDIO], check=True, timeout=600)
    G = []
    for m, name in MODELS.items():
        mp = os.path.join(W, "m", m, name); j = os.path.join(O, "studio_plan_%s.json" % m); e = xe.env_for(bins["u"]); e["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"), "--fakebin", os.path.join(bins["u"], "llama-server"), "--model", mp, "--ctx", "0", "--spec", "auto", "--label", m, "--out-json", j], capture_output=True, text=True, env=e, timeout=900, errors="replace")
        open(O + "/studio_plan_%s.log" % m, "w").write(r.stdout + r.stderr); rj = json.load(open(j)) if r.returncode == 0 and os.path.exists(j) else {}
        if not rj.get("argv"): void.append(m + ": no Studio launch"); continue
        argv = xe.clean(rj["argv"], os.path.dirname(mp)); env = {k: v for k, v in (rj.get("env_added") or {}).items() if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_"))}
        if any(k.decode() in env for k in NEW): void.append(m + ": Studio sets a switch of the two rows")
        C.append("- %s, Studio %s (ROCm torch sees the GPU: %s) plans: `%s`, environment %s" % (m, STUDIO[:9], gpu, " ".join(x if "/" not in x else os.path.basename(x) for x in argv), env))
        if "--threads" not in argv: argv += ["--threads", "16"]
        arm = lambda n, b, sw: {"name": n, "cmd": [os.path.join(bins[b], "llama-server"), "-m", mp, "--host", "127.0.0.1", "--port", str(xe.PORT)] + argv, "port": xe.PORT, "ready_s": 1200, "extra_body": xe.EX, "env": dict(env, LD_LIBRARY_PATH=bins[b] + ":" + bins["u"], **sw), "files": [mp], "studio_warm": True}
        G.append({"name": m, "arms": [arm("P", "p", {}), arm("O", "o", SW), arm("N", "n", SW)]})
    pp = os.path.join(O, "plan.json"); json.dump({"prompts": HERE + "/prompts.json", "rounds": ROUNDS, "groups": G, "scens": [s for s, _ in SC], "mem": "amdgpu", "idle_mib": 10**9}, open(pp, "w"), indent=1); flush()
    log("bench rc", subprocess.call([sys.executable, "-X", "utf8", "-u", HERE + "/h8bench.py", "run", pp, O + "/bench"]))
    for g in G: judge(O + "/bench/" + g["name"], g["name"])


def judge(d, m):
    R = [json.loads(l) for l in open(d + "/rows.jsonl")]; ok = [r for r in R if r["status"] == "ok"]; err = [r for r in R if r["status"] not in ("ok", "peak")]; v0 = []; fail = []
    if err: v0.append("%d failed requests or starts: %s" % (len(err), sorted({(r["arm"], r["status"]) for r in err})))
    T = {(r["scen"], r["round"], r["arm"]): (r["sha"], bool(r.get("text"))) for r in ok}; full = [k for k in T if k[2] == "O" and T[k][1]]; same = sum(T.get(k[:2] + ("N",)) == T[k] for k in full); today = sum(T.get(k[:2] + ("P",)) == T[k] for k in full)
    if not full: v0.append("no reply with text")
    elif same != len(full): fail.append("other texts than O: %d of %d equal" % (same, len(full)))
    for a in NM:
        for r in range(ROUNDS):
            t = open("%s/srv_%s_r%d.log" % (d, a, r), errors="replace").read(); mk = tuple(int(x in t) for x in MK)
            if mk != ((0, 0, 0) if a == "P" else (1, 1, 0)): v0.append("%s round %d: kernels %s" % (a, r, mk))
            if not r: S.append("- %s: %s, compute buffers %s" % (a, re.findall(r"n_ubatch += *\d+", t)[:1], [(x, float(y)) for x, y in re.findall(r"(ROCm0|ROCm_Host) compute buffer size = *([\d.]+) MiB", t)][:2]))
    f = lambda s, r: r.get("srv_pp") if s.startswith("pp") else r.get("srv_dec")
    S.extend(["", "| tok/s, server clock, median (range) | today P | form measured before O | new form N | N / O | N / P |", "|---|---|---|---|---|---|"])
    for s, n in SC:
        v = {a: [f(s, r) for r in ok if r["scen"] == s and r["arm"] == a and f(s, r)] for a in NM}
        if any(len(x) < ROUNDS for x in v.values()): v0.append("cell " + s); continue
        q = {a: st.median(x) for a, x in v.items()}; k, g = q["N"] / q["O"], q["N"] / q["P"]; S.append("| %s | " % n + " | ".join("%.1f (%.1f to %.1f)" % (q[x], min(v[x]), max(v[x])) for x in NM) + " | %.3f | %.3f |" % (k, g))
        if k < 0.985: fail.append("%s %.3f of O" % (s, k))
        if g < {"pp8k": 1.5, "pp32k": 1.8}.get(s, 0): fail.append("%s %.3f of today" % (s, g))
    S.append("- texts of O: N %d of %d, today %d" % (same, len(full), today)); S.append("- **%s**" % ("VOID, " + "; ".join(v0) if v0 else "FAIL, " + "; ".join(fail) if fail else "PASS")); void.extend(v0); bad.extend(fail)


def flush():
    open(O + "/CHECKS.md", "w").write("\n".join(["# Rows 635 and 638, new form without a change of existing kernels, gfx1151: checks", "void: %s" % void, "failed: %s" % bad, ""] + C) + "\n")
    if S: open(O + "/SPEEDS.md", "w").write("\n".join(["# Inkling-2-Mini UD-Q4_K_XL, one gfx1151 machine, one job, %d rounds" % ROUNDS, "void: %s" % void, "failed: %s" % bad, ""] + S) + "\n")


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-700:])
    finally: flush(); print(open(O + "/CHECKS.md").read(), flush=True)
