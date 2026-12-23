#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r182ci.py: o1 r151, QUEUE_VERIFY row 182 on one AMD CI gfx1151 (Strix Halo, Radeon 8060S) Linux runner.

Question: on the r14.2 ROCm build, GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 (U) changes Qwen4-35B-A3B UD-Q4_K_XL greedy text vs the same
argv without it (C) (#24596 run 50554893943: 6/10 outputs differ; U's d16k texts degenerate into repetition, which is why its MTP
acceptance rose 0.30 -> 0.75). Which arm is right, where does it diverge, and what fixes it?
Inputs (public only, no token): unslothai/llama.cpp release b13171-mix-036ab38 (r14.2) ROCm gfx1151 app tarball (the shipped
binary, sha = GitHub digest) and release source (sha checked) + rel2src182.diff (tdump182: greedy prefill/decode with per-node
checksums) + probe182.diff (debug knobs, default off: GGML_O1_UMA_NO_COARSE skips hipMemAdviseSetCoarseGrain on managed buffers,
GGML_O1_UMA_D2D_DEFAULT makes the same-device async copies cudaMemcpyDefault), built here for gfx1151 (HIP) and CPU-only.
Model unsloth/Qwen4-35B-A3B-GGUF @ 3260a77d (sha = LFS oid). Studio argv = the plan-only capture of run 50554893943 (sthip_captured.json).
Phases (each records into out/r182_status.json; summ182.py writes SUMMARY182.md + verdict182.json):
  repro  shipped bin, Studio argv: C_mtp U_mtp C_off U_off (off = the same argv minus the 3 --spec-* flags), small argv
         (-c 65536 -np 1, no --kv-unified / mmproj) C_s U_s, built bin B_C_mtp B_U_mtp; d16k + 3-turn chat, greedy; text md5 +
         degeneracy (distinct word-4-gram ratio)
  kld    reference = CPU-only build (no GPU at all), wiki.test.raw, -c 16384 --chunks 1 (scored tokens at kv 8192..16384);
         ROCm arms C_pb U_pb (-b/-ub 1024, Studio's ubatch) C_db U_db (-b/-ub 8: the decode-size kernels) C_pb_aa (A/A)
  tdump  tdump182 none-mode (no callback) C U C_aa on the d16k text (16000 tokens + 256 greedy steps), small then Studio-size
         context; at the first diverging call: filter mode (per-layer outputs, calls 0..k) then all nodes + sources at that call
         (and the call before when state differs) -> first differing op, classified OP / SRC_STATE / SRC_STALE (cmp182.py)
  probe  none-mode U with each knob (NO_COARSE, D2D_DEFAULT, HSA_XNACK=1, GGML_CUDA_DISABLE_FUSION=1 vs its own C) -> which one
         makes U == C; the best knob re-checked on the server (B_U_mtp + knob vs B_C_mtp)
  ops    test-backend-ops -b ROCm0 C vs U on the ops Qwen4 uses (GDN, SSM_CONV, SOLVE_TRI, CONCAT, CPY, SET_ROWS, FA, MMID, ...)
  python -u r182ci.py --work DIR [--budget-min 140] [--threads 16] [--phases repro,kld,tdump,probe,ops]
         dry run: --bins-hip D --bins-cpu D --bin-ship D --model-dir D
Exit 0 = status written; 3 = VOID before any measurement.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, tarfile, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
for k in [k for k in os.environ if k.startswith(("GGML_", "LLAMA_ARG_", "LLAMA_MTP_", "TD_", "HSA_XNACK"))]:
    os.environ.pop(k)
os.environ["QB_NDEC"] = "512"; os.environ["QB_CHAT_N"] = "512"  # as run 50554893943
import qbench  # noqa: E402
import cmp182  # noqa: E402

TAG = "b13171-mix-036ab38"
REL = "https://github.com/unslothai/llama.cpp/releases/download/%s/" % TAG
SRC = (REL + "llama.cpp-source-%s.tar.gz" % TAG, "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2")
SHIP = (REL + "app-%s-linux-x64-rocm-gfx1151.tar.gz" % TAG, "b65c9a99c0a77f83ad789ae38098bce6f7d6ac43f029234974482fe2fd7ceb4b")
DIFFS = {"rel2src182.diff": "d324374433abae543196a12ee9fc135e89da6d6270208357337c2a4769f3a916",
         "probe182.diff": "d3156c3ba26f95fbe14f2e27bf4c53bd8b288c88614517376f7e97b63025395d"}
THEROCK_IDX = "https://repo.amd.com/rocm/whl/gfx1151/"
HF = "https://huggingface.co/%s/resolve/%s/%s"
REPO, REV = "unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad"
MFILES = [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6"),
          ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
          ("mmproj-F16.gguf", "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6")]
UMA = {"GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1"}
UMA_LINE = r"GGML_CUDA_ENABLE_UNIFIED_MEMORY is set, allocating device memory as managed"
KNOBS = {"NO_COARSE": ({"GGML_O1_UMA_NO_COARSE": "1"}, r"o1 probe: GGML_O1_UMA_NO_COARSE=1"),
         "D2D_DEFAULT": ({"GGML_O1_UMA_D2D_DEFAULT": "1"}, r"o1 probe: GGML_O1_UMA_D2D_DEFAULT=1"),
         "XNACK": ({"HSA_XNACK": "1"}, None),
         "NOFUSION": ({"GGML_CUDA_DISABLE_FUSION": "1"}, None)}
OPS = ["GATED_DELTA_NET", "SSM_CONV", "SOLVE_TRI", "CONCAT", "CPY", "SET_ROWS", "GET_ROWS", "ARGSORT", "TOP_K", "FLASH_ATTN_EXT",
       "MUL_MAT_ID", "MUL_MAT", "CUMSUM", "SOFT_MAX", "RMS_NORM", "ROPE"]
DROP = {"-m": 1, "--model": 1, "--port": 1, "--host": 1, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1,
        "--video-ffmpeg-dir": 1}
SPEC = {"--spec-type": 1, "--spec-draft-n-max": 1, "--spec-draft-sampling": 1}
PORT = int(os.environ.get("R182_PORT", "18451"))
# R182_KLD_CTX / R182_TD_NPROMPT / R182_TD_NGEN: dry-run sizes only (the runner uses the defaults)
EX = {"chat_template_kwargs": {"enable_thinking": False}}
OUT = None
T0 = time.time()


def log(*a):
    print(time.strftime("%H:%M:%S"), "[%5.1f min]" % ((time.time() - T0) / 60), *a, flush=True)


def left_min(st):
    return st["budget_min"] - (time.time() - T0) / 60


def fetch(url, dest, sha):
    if os.path.exists(dest + ".ok"):
        return True, "have"
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    croot = os.environ.get("AMD_CI_CACHE_ROOT")
    cf = os.path.join(croot, "f3models", sha[:16] + "_" + os.path.basename(dest)) if croot else None
    if cf and os.path.exists(cf + ".ok"):
        try:
            try:
                os.link(cf, dest)
            except OSError:
                shutil.copyfile(cf, dest)
            open(dest + ".ok", "w").close()
            return True, "CACHE_HIT"
        except Exception as e:  # noqa: BLE001
            log("cache read failed", e)
    last = None
    for _ in range(6):
        try:
            h = hashlib.sha256(); n = 0
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if h.hexdigest() != sha:
                last = "SHA_BAD got %s" % h.hexdigest(); continue
            open(dest + ".ok", "w").close()
            if cf and n > 1e9:
                try:
                    os.makedirs(os.path.dirname(cf), exist_ok=True)
                    if shutil.disk_usage(os.path.dirname(cf)).free > n + 80 * 2 ** 30:
                        try:
                            os.link(dest, cf)
                        except OSError:
                            shutil.copyfile(dest, cf)
                        open(cf + ".ok", "w").close()
                except Exception:  # noqa: BLE001
                    pass
            return True, "SHA_OK %.2f GB" % (n / 1e9)
        except Exception as e:  # noqa: BLE001
            last = "%s: %s" % (type(e).__name__, e); time.sleep(10)
    return False, last


def run(cmd, logf, env=None, timeout=None, cwd=None):
    with open(logf, "a", encoding="utf-8", errors="replace") as lf:
        lf.write("$ %s\n" % " ".join(cmd)); lf.flush()
        try:
            return subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=timeout, cwd=cwd).returncode
        except subprocess.TimeoutExpired:
            lf.write("TIMEOUT %s s\n" % timeout); return 124
        except OSError as e:
            lf.write("OSError %s\n" % e); return 127


# ------------------------------------------------------------------ build
def hip_env(W, st):
    env = dict(os.environ)
    if os.path.exists("/opt/rocm/lib/llvm/bin/clang++") and os.path.exists("/opt/rocm/lib/cmake/hip"):
        R, llvm = "/opt/rocm", "/opt/rocm/lib/llvm/bin"; st["rocm"] = {"kind": "opt", "root": R}
    else:
        vd = os.path.join(W, "venv_rocm"); py = os.path.join(vd, "bin", "python")
        if not os.path.exists(py):
            subprocess.run([sys.executable, "-m", "venv", vd], timeout=600)
        r = subprocess.run([py, "-m", "pip", "install", "-q", "--index-url", THEROCK_IDX, "rocm[libraries,devel]"], capture_output=True,
                           text=True, timeout=3000)
        open(os.path.join(OUT, "pip_rocm.log"), "w").write(r.stdout[-8000:] + r.stderr[-8000:])
        rs = os.path.join(vd, "bin", "rocm-sdk")
        subprocess.run([rs, "init"], capture_output=True, timeout=1200)
        R = subprocess.run([rs, "path", "--root"], capture_output=True, text=True).stdout.strip()
        if not R or not os.path.exists(os.path.join(R, "lib", "llvm", "bin", "clang++")):
            log("FATAL no HIP toolchain"); return None
        llvm = os.path.join(R, "lib", "llvm", "bin"); st["rocm"] = {"kind": "therock-pip", "root": R}
    env.update(HIP_PATH=R, ROCM_PATH=R, HIP_PLATFORM="amd", PATH=os.path.join(R, "bin") + ":" + llvm + ":" + env.get("PATH", ""))
    for root, _, files in os.walk(R):
        if "ocml.bc" in files:
            env["HIP_DEVICE_LIB_PATH"] = root; break
    return env, ["-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DCMAKE_PREFIX_PATH=" + R,
                 "-DCMAKE_C_COMPILER=" + os.path.join(llvm, "clang"), "-DCMAKE_CXX_COMPILER=" + os.path.join(llvm, "clang++"),
                 "-DCMAKE_HIP_COMPILER=" + os.path.join(llvm, "clang++")]


def prepare_source(W, st, with_probe=True):
    ok, msg = fetch(SRC[0], os.path.join(W, "dl", os.path.basename(SRC[0])), SRC[1])
    if not ok:
        st["void"].append("source: %s" % msg); return None
    S = os.path.join(W, "src_p" if with_probe else "src_t")
    shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(os.path.join(W, "dl", os.path.basename(SRC[0]))) as tf:
        tf.extractall(S)
    S = os.path.join(S, os.listdir(S)[0])
    subprocess.call(["git", "-C", S, "init", "-q"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for d in (["rel2src182.diff", "probe182.diff"] if with_probe else ["rel2src182.diff"]):
        p = os.path.join(HERE, d)
        if hashlib.sha256(open(p, "rb").read()).hexdigest() != DIFFS[d]:
            st["void"].append("%s sha mismatch" % d); return None
        if run(["git", "-C", S, "apply", "--whitespace=nowarn", p], os.path.join(OUT, "patch.log")):
            st["void"].append("%s does not apply" % d); return None
    return S


def build(W, S, kind, st, tag):
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF", "-DBUILD_SHARED_LIBS=ON",
             "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    env = dict(os.environ)
    if kind == "hip":
        r = hip_env(W, st)
        if r is None:
            return None
        env, extra = r; flags += extra
        targets = ["llama-server", "llama-perplexity", "test-backend-ops", "tdump182"]
    else:
        flags += ["-DGGML_AVX2=ON", "-DGGML_FMA=ON", "-DGGML_F16C=ON", "-DGGML_BMI2=ON"]
        targets = ["llama-perplexity", "tdump182"]
    Bd = os.path.join(W, "build_" + tag); t = time.time()
    if run(["cmake", "-S", S, "-B", Bd] + flags, os.path.join(OUT, "cmake_%s.log" % tag), env=env):
        return None
    if run(["cmake", "--build", Bd, "--target"] + targets + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_%s.log" % tag), env=env):
        return None
    d = os.path.join(W, "bins", tag)
    shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    for root, _, files in os.walk(Bd):
        for f in files:
            if ".so" in f and not os.path.exists(os.path.join(d, f)):
                shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st.setdefault("build_s", {})[tag] = round(time.time() - t)
    log("built", tag, st["build_s"][tag], "s")
    return d


def unpack_ship(W, st):
    arc = os.path.join(W, "dl", os.path.basename(SHIP[0]))
    ok, msg = fetch(SHIP[0], arc, SHIP[1])
    if not ok:
        st["void"].append("shipped tarball: %s" % msg); return None
    d = os.path.join(W, "ship"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    with tarfile.open(arc) as tf:
        tf.extractall(d)
    return os.path.dirname(next(os.path.join(r, "llama-server") for r, _, fs in os.walk(d) if "llama-server" in fs))


# ------------------------------------------------------------------ helpers
def benv(d, st, extra=None):
    e = dict(os.environ)
    libs = [d]
    if st.get("rocm", {}).get("root"):
        libs.append(os.path.join(st["rocm"]["root"], "lib"))
    for p in ("/opt/rocm/lib", "/opt/rocm/lib/llvm/lib"):
        if os.path.isdir(p):
            libs.append(p)
    e["LD_LIBRARY_PATH"] = os.pathsep.join(libs + [e.get("LD_LIBRARY_PATH", "")])
    e["CUDA_VISIBLE_DEVICES"] = "0"; e["ROCR_VISIBLE_DEVICES"] = "0"  # as Studio's capture
    e.update(extra or {})
    return e


def strip(argv, flags):
    out, i = [], 0
    while i < len(argv):
        if argv[i] in flags:
            i += 1 + flags[argv[i]]; continue
        out.append(argv[i]); i += 1
    return out


def studio_tail(mdir):
    cap = json.load(open(os.path.join(HERE, "sthip_captured.json"), encoding="utf-8"))
    a = strip(cap["argv"][1:], DROP)
    for i, x in enumerate(a):
        if x == "--mmproj":
            a[i + 1] = os.path.join(mdir, "mmproj-F16.gguf")
    return a


def small(argv):
    a = strip(argv, {"--kv-unified": 0, "--mmproj": 1})
    for i, x in enumerate(a):
        if x == "-c":
            a[i + 1] = "65536"
        if x == "--parallel":
            a[i + 1] = "1"
    return a


def degeneracy(text):
    """distinct char-16-gram ratio: ~0.8-1.0 for normal prose / code, < 0.6 for repetition loops (run 50554893943: U texts
    0.27-0.48, every C text >= 0.78)."""
    if len(text) < 200:
        return None
    g = [text[i:i + 16] for i in range(len(text) - 15)]
    return round(len(set(g)) / len(g), 3)


def wait_health(port, p, limit=1500):
    t = time.time()
    while time.time() - t < limit:
        if p.poll() is not None:
            return False
        if qbench.health(port, "/health"):
            return True
        time.sleep(2)
    return False


def kill(p):
    try:
        os.killpg(p.pid, 9)
    except Exception:  # noqa: BLE001
        pass
    try:
        p.wait(30)
    except Exception:  # noqa: BLE001
        pass


def server_arm(name, d, model, argv, env, R, st, scens=("d16k", "chat")):
    lf = os.path.join(OUT, "srv_%s.log" % name)
    cmd = [os.path.join(d, "llama-server"), "-m", model, "--port", str(PORT), "--host", "127.0.0.1"] + argv
    with open(lf, "w") as f:
        f.write("$ %s\nenv+ %s\n" % (" ".join(cmd), json.dumps({k: v for k, v in env.items() if k.startswith(("GGML", "HSA"))})))
    t = time.time()
    p = subprocess.Popen(cmd, stdout=open(lf, "a"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
    rows = []
    try:
        if not wait_health(PORT, p):
            rows.append({"arm": name, "status": "launch_fail", "rc": p.poll()}); return rows
        load = round(time.time() - t, 1)
        for sc in scens:
            try:
                for r in qbench.scenario(PORT, sc, R, EX):
                    r.update(arm=name, scen=sc, status="ok", load_s=load, md5=hashlib.md5(r["text"].encode()).hexdigest()[:12],
                             degen=degeneracy(r["text"]))
                    rows.append(r)
            except Exception as e:  # noqa: BLE001
                rows.append({"arm": name, "scen": sc, "status": "err", "err": str(e)[:300]})
    finally:
        alive = p.poll() is None
        kill(p)
    txt = open(lf, encoding="utf-8", errors="replace").read()
    rows.append({"arm": name, "status": "end", "alive": alive, "uma_line": bool(re.search(UMA_LINE, txt)),
                 "fault": len(re.findall(r"Memory access fault|HSA_STATUS_ERROR|illegal|Segmentation fault|GGML_ASSERT", txt)),
                 "probe_lines": sorted(set(re.findall(r"o1 probe: (\w+)=1", txt)))})
    with open(os.path.join(OUT, "rows182.jsonl"), "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    log("server", name, [(r.get("scen"), r.get("turn"), r.get("md5"), r.get("degen"), r.get("draft_acc")) for r in rows if r.get("status") == "ok"])
    return rows


# ------------------------------------------------------------------ phases
def phase_repro(st, ship, hip, model, mdir, R):
    tail = studio_tail(mdir)
    off = strip(tail, SPEC)
    st["argv"] = {"mtp": tail, "off": off, "small_off": small(off)}
    arms = []
    if ship:
        arms += [("C_mtp", ship, tail, {}), ("U_mtp", ship, tail, UMA), ("C_off", ship, off, {}), ("U_off", ship, off, UMA),
                 ("C_s", ship, small(off), {}), ("U_s", ship, small(off), UMA)]
    if hip:
        arms += [("B_C_mtp", hip, tail, {}), ("B_U_mtp", hip, tail, UMA)]
    for name, d, a, e in arms:
        if left_min(st) < 25:
            st["not_run"].append("repro %s: budget" % name); continue
        server_arm(name, d, model, a, benv(d, st, e), R, st)


def ppl_parse(txt):
    g = lambda pat: (float(m.group(1)) if (m := re.search(pat, txt, re.M)) else None)  # noqa: E731
    return {"ppl": g(r"^Mean PPL\(Q\)\s*:\s*([-0-9.e]+)") or g(r"Final estimate: PPL = ([-0-9.e]+)"),
            "ppl_base": g(r"^Mean PPL\(base\)\s*:\s*([-0-9.e]+)"), "mean_kld": g(r"^Mean\s+KLD:\s+([-0-9.e]+)"),
            "max_kld": g(r"^Maximum KLD:\s+([-0-9.e]+)"), "kld_999": g(r"^99\.9%\s+KLD:\s+([-0-9.e]+)"),
            "same_top_p": g(r"^Same top p:\s+([-0-9.e]+)"), "uma_line": bool(re.search(UMA_LINE, txt))}


def phase_kld(W, st, cpu, hip, model, threads):
    res = st.setdefault("kld", {})
    base = os.path.join(W, "kld_base.bin")
    wiki = os.path.join(HERE, "wiki.test.raw")
    common = ["-m", model, "-f", wiki, "-c", os.environ.get("R182_KLD_CTX", "16384"), "--chunks", "1"]
    ref = None
    if cpu and left_min(st) > 30:
        lf = os.path.join(OUT, "kld_REF_cpu.log"); t = time.time()
        rc = run([os.path.join(cpu, "llama-perplexity")] + common + ["-b", "2048", "-ub", "512", "-t", str(threads), "-ngl", "0",
                  "--kl-divergence-base", base], lf, env=benv(cpu, {}), timeout=int(60 * min(50, left_min(st) - 20)))
        res["REF"] = dict(ppl_parse(open(lf, encoding="utf-8", errors="replace").read()), rc=rc, ref="cpu", s=round(time.time() - t))
        ref = "cpu" if rc == 0 else None
    if ref is None and hip:
        # weaker fallback: ROCm without the variable as the base (gives the U-vs-C magnitude, not which is right)
        lf = os.path.join(OUT, "kld_REF_rocmC.log")
        rc = run([os.path.join(hip, "llama-perplexity")] + common + ["-b", "1024", "-ub", "1024", "-ngl", "99", "--fit", "off", "-fa", "on",
                  "--kl-divergence-base", base], lf, env=benv(hip, st), timeout=3600)
        res["REF"] = dict(ppl_parse(open(lf, encoding="utf-8", errors="replace").read()), rc=rc, ref="rocm_C")
        ref = "rocm_C" if rc == 0 else None
    st["kld_ref"] = ref
    if not ref or not hip:
        st["not_run"].append("kld arms: no reference"); return
    arms = [("C_pb", {}, "1024"), ("U_pb", UMA, "1024"), ("C_db", {}, "8"), ("U_db", UMA, "8"), ("C_pb_aa", {}, "1024")]
    for name, e, b in arms:
        if left_min(st) < 15:
            st["not_run"].append("kld %s: budget" % name); continue
        lf = os.path.join(OUT, "kld_%s.log" % name); t = time.time()
        rc = run([os.path.join(hip, "llama-perplexity")] + common + ["-b", b, "-ub", b, "-ngl", "99", "--fit", "off", "-fa", "on",
                  "--kl-divergence-base", base, "--kl-divergence"], lf, env=benv(hip, st, e), timeout=2400)
        res[name] = dict(ppl_parse(open(lf, encoding="utf-8", errors="replace").read()), rc=rc, s=round(time.time() - t))
        log("kld", name, json.dumps(res[name]))
    try:
        os.remove(base)
    except OSError:
        pass


def tdump(hip, st, model, prompt, tag, env, extra_args, td, threads, n_gen=None):
    if n_gen is None:
        n_gen = int(os.environ.get("R182_TD_NGEN", "256"))
    d = os.path.join(OUT, "td"); os.makedirs(d, exist_ok=True)
    tok = os.path.join(d, "tok_%s.tsv" % tag); nodes = os.path.join(d, "nodes_%s.tsv" % tag)
    e = benv(hip, st, env); e.update({"TD_OUT": tok, "TD_DUMP": nodes, "TD_NPROMPT": os.environ.get("R182_TD_NPROMPT", "16000")}); e.update(td)
    lf = os.path.join(d, "td_%s.log" % tag)
    rc = run([os.path.join(hip, "tdump182"), "-m", model, "-f", prompt, "-n", str(n_gen), "-ngl", "99", "--fit", "off", "-fa", "on",
              "-t", str(threads)] + extra_args, lf, env=e, timeout=3600)
    txt = open(lf, encoding="utf-8", errors="replace").read()
    return {"rc": rc, "tok": tok, "nodes": nodes if os.path.exists(nodes) else None, "uma_line": bool(re.search(UMA_LINE, txt)),
            "probe_lines": sorted(set(re.findall(r"o1 probe: (\w+)=1", txt)))}


def phase_tdump(W, st, hip, model, R, threads):
    prompt = os.path.join(W, "d16k_prompt.txt")
    open(prompt, "w", encoding="utf-8").write(R["d16k"] + "\n\nWrite an original story of about 600 words about %s. Do not quote or "
                                                          "summarise any text above.\n" % R["story"])
    T = st.setdefault("tdump", {})
    sizes = [("small", ["-c", "32768", "-b", "1024", "-ub", "1024"]),
             ("studio", ["-c", "1048576", "-np", "4", "--kv-unified", "-b", "2048", "-ub", "1024"])]
    for sz, args in sizes:
        if left_min(st) < 20:
            st["not_run"].append("tdump %s: budget" % sz); break
        runs = {a: tdump(hip, st, model, prompt, "%s_%s" % (sz, a), e, args, {"TD_MODE": "none"}, threads)
                for a, e in (("C", {}), ("U", UMA), ("C_aa", {}))}
        T[sz] = {"args": args, "runs": {k: {kk: vv for kk, vv in v.items() if kk not in ("tok", "nodes")} for k, v in runs.items()}}
        if any(r["rc"] for r in runs.values()):
            T[sz]["error"] = "tdump rc %s" % {k: v["rc"] for k, v in runs.items()}; continue
        T[sz]["aa"] = cmp182.tokens(runs["C"]["tok"], runs["C_aa"]["tok"])
        T[sz]["uc"] = cmp182.tokens(runs["C"]["tok"], runs["U"]["tok"])
        log("tdump", sz, "A/A identical", T[sz]["aa"]["identical"], "U vs C", json.dumps(T[sz]["uc"]))
        if not T[sz]["uc"]["identical"]:
            T["diverge"] = sz; T["args"] = args
            break
    sz = T.get("diverge")
    if not sz:
        return
    args = T["args"]; k = T[sz]["uc"]["first_logits_diff"]["call"]
    # filter mode over calls 0..k: first diverging per-layer output
    if left_min(st) > 15:
        fa = {a: tdump(hip, st, model, prompt, "flt_%s" % a, e, args, {"TD_MODE": "filter", "TD_CALLS": "0:%d" % k}, threads, n_gen=max(0, k - T[sz]["uc"]["prefill_calls"] + 1))
              for a, e in (("C", {}), ("U", UMA))}
        if fa["C"]["nodes"] and fa["U"]["nodes"]:
            T["filter"] = cmp182.nodes(fa["C"]["nodes"], fa["U"]["nodes"])
            T["filter_tok"] = cmp182.tokens(fa["C"]["tok"], fa["U"]["tok"])
            T["filter_ops"] = cmp182.ops_histogram(fa["C"]["nodes"], fa["U"]["nodes"])
            log("tdump filter", json.dumps(T["filter"])[:600])
    f = T.get("filter") or {}
    c1 = f["first"]["call"] if f.get("first") else k
    T["sync_sensitive"] = bool(T.get("filter_tok")) and T["filter_tok"]["identical"]
    # all nodes + sources at the first diverging call, and the call before it when a state source differs
    for call in (c1, c1 - 1):
        if call < 0 or left_min(st) < 12:
            break
        aa = {a: tdump(hip, st, model, prompt, "all%d_%s" % (call, a), e, args, {"TD_MODE": "all", "TD_SRCS": "1", "TD_CALLS": "%d:%d" % (call, call)},
                       threads, n_gen=max(0, call - T[sz]["uc"]["prefill_calls"] + 1)) for a, e in (("C", {}), ("U", UMA))}
        if not (aa["C"]["nodes"] and aa["U"]["nodes"]):
            break
        r = cmp182.nodes(aa["C"]["nodes"], aa["U"]["nodes"])
        r["ops"] = cmp182.ops_histogram(aa["C"]["nodes"], aa["U"]["nodes"])
        T["all_%d" % call] = r
        log("tdump all", call, json.dumps(r)[:600])
        if r.get("class") != "SRC_STATE":
            break


def phase_probe(W, st, hip, model, threads):
    T = st.get("tdump", {})
    if not T.get("diverge"):
        st["not_run"].append("probe: tdump showed no divergence"); return
    args = T["args"]; prompt = os.path.join(W, "d16k_prompt.txt")
    P = st.setdefault("probe", {})
    base_c = os.path.join(OUT, "td", "tok_%s_C.tsv" % T["diverge"])
    for name, (env, line) in KNOBS.items():
        if left_min(st) < 10:
            st["not_run"].append("probe %s: budget" % name); continue
        e = dict(UMA); e.update(env)
        u = tdump(hip, st, model, prompt, "probe_%s_U" % name, e, args, {"TD_MODE": "none"}, threads)
        ref = base_c
        if name == "NOFUSION":  # fusion off changes C's numerics too: compare against C with fusion off
            c = tdump(hip, st, model, prompt, "probe_%s_C" % name, env, args, {"TD_MODE": "none"}, threads); ref = c["tok"]
        r = cmp182.tokens(ref, u["tok"]) if u["rc"] == 0 else {"error": "rc %s" % u["rc"]}
        r["engaged"] = (line is None) or any(name in pl for pl in u.get("probe_lines", []))
        r["uma_line"] = u["uma_line"]
        P[name] = r
        log("probe", name, json.dumps(r)[:400])
    fixes = [n for n, r in P.items() if r.get("identical") and r.get("engaged")]
    st["probe_fixes"] = fixes
    if fixes and left_min(st) > 12:
        n = fixes[0]
        st["probe_server"] = n


def phase_ops(st, hip):
    O = st.setdefault("ops", {})
    for op in OPS:
        if left_min(st) < 6:
            st["not_run"].append("ops %s: budget" % op); continue
        for arm, e in (("C", {}), ("U", UMA)):
            lf = os.path.join(OUT, "ops", "%s_%s.log" % (op, arm)); os.makedirs(os.path.dirname(lf), exist_ok=True)
            rc = run([os.path.join(hip, "test-backend-ops"), "test", "-b", "ROCm0", "-o", op], lf, env=benv(hip, st, e), timeout=600)
            txt = open(lf, encoding="utf-8", errors="replace").read()
            fails = sorted(set(m.strip() for m in re.findall(r"^\s*(\S.*?):\s*FAIL\s*$", txt, re.M)))
            O.setdefault(op, {})[arm] = {"rc": rc, "ok": len(re.findall(r":\s*OK\s*$", txt, re.M)), "fail": len(fails), "fail_ids": fails[:40],
                                         "uma_line": bool(re.search(UMA_LINE, txt))}
        c, u = O[op]["C"], O[op]["U"]
        O[op]["u_only_fails"] = sorted(set(u["fail_ids"]) - set(c["fail_ids"]))
        log("ops", op, "C ok/fail %d/%d U ok/fail %d/%d" % (c["ok"], c["fail"], u["ok"], u["fail"]))


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--budget-min", type=float, default=140)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--phases", default="repro,kld,tdump,probe,ops")
    ap.add_argument("--bins-hip"); ap.add_argument("--bins-cpu"); ap.add_argument("--bin-ship"); ap.add_argument("--model-dir")
    a = ap.parse_args()
    W = os.path.abspath(a.work); OUT = os.path.join(W, "out"); os.makedirs(OUT, exist_ok=True)
    st = {"void": [], "not_run": [], "budget_min": a.budget_min, "phases": a.phases.split(","), "started": time.strftime("%F %T")}
    sf = os.path.join(OUT, "r182_status.json")

    def save():
        st["elapsed_min"] = round((time.time() - T0) / 60, 1)
        json.dump(st, open(sf, "w"), indent=1)

    mdir = a.model_dir or os.path.join(W, "m")
    ready = {}

    def dl():
        for f, sha in MFILES:
            ok, msg = fetch(HF % (REPO, REV, f), os.path.join(mdir, os.path.basename(f)), sha)
            log("model", f, ok, msg)
            if not ok:
                st["void"].append("model %s: %s" % (f, msg)); return
        ready["m"] = True
    th = None
    if a.model_dir:
        ready["m"] = True
    else:
        th = threading.Thread(target=dl, daemon=True); th.start()
    ship, hip, cpu = a.bin_ship, a.bins_hip, a.bins_cpu
    if not (ship or hip or cpu):
        ship = unpack_ship(W, st)
        S = prepare_source(W, st, with_probe=True)
        if S:
            hip = build(W, S, "hip", st, "hip")
            if hip is None:  # the debug knobs are the only extra HIP code: retry without them, probes become NOT RUN
                st["probe_build_failed"] = True
                S2 = prepare_source(W, st, with_probe=False)
                hip = build(W, S2, "hip", st, "hip_t") if S2 else None
            cpu = build(W, S, "cpu", st, "cpu")
    st["bins"] = {"ship": ship, "hip": hip, "cpu": cpu}
    if th:
        th.join()
    save()
    if not ready.get("m") or not (ship or hip):
        st["void"].append("no model or no ROCm binary"); save(); return 3
    model = os.path.join(mdir, os.path.basename(MFILES[0][0]))
    R = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))["rounds"][0]
    if "repro" in st["phases"]:
        phase_repro(st, ship, hip, model, mdir, R); save()
    if "kld" in st["phases"]:
        phase_kld(W, st, cpu, hip, model, a.threads); save()
    if "tdump" in st["phases"] and hip:
        phase_tdump(W, st, hip, model, R, a.threads); save()
    if "probe" in st["phases"] and hip and not st.get("probe_build_failed"):
        phase_probe(W, st, hip, model, a.threads); save()
        if st.get("probe_server") and left_min(st) > 10:
            n = st["probe_server"]; e = dict(UMA); e.update(KNOBS[n][0])
            server_arm("B_U_mtp_" + n, hip, model, studio_tail(mdir), benv(hip, st, e), R, st, scens=("d16k",))
            save()
    if "ops" in st["phases"] and hip:
        phase_ops(st, hip); save()
    save()
    r = subprocess.run([sys.executable, os.path.join(HERE, "summ182.py"), OUT], capture_output=True, text=True)
    open(os.path.join(OUT, "summ182.log"), "w").write(r.stdout + r.stderr)
    print(r.stdout[-6000:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
