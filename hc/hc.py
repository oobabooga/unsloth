#!/usr/bin/env python3
"""HIP hc mix fusion (stacked on pin #563) on gfx1151, Linux ROCm and Windows HIP.

  hc.py prep --work W          toolchain, source, base and pin builds, model download
  hc.py run  --work W --phases ops,hcb,kld,bench,ctx --rounds 3

Source: base = unslothai release source b13146-mix-b2e591c (src/base.tar.xz), pin = base + src/pin.diff.
Both arms also get the hcbench harness (hcbench/, a timing tool, identical in both). Arms at run time:
base, pin, kill (pin binary, GGML_HIP_HC_MIX2=0), b2 (base binary again: A/A), p2 / p8 (pin, rows per down block).
Outputs under W/out: build logs, ops_<arm>.txt, hcb.jsonl, kld.jsonl, bench.jsonl, ctx.jsonl, summary.txt.
"""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, platform, shutil, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = platform.system() == "Windows"
EXE = ".exe" if WIN else ""
HF = "https://huggingface.co/unsloth/%s/resolve/%s/%s"
MODELS = {
    "q4": ("Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
           [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144),
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240)]),
}
ARM_ENV = {"kill": ("pin", {"GGML_HIP_HC_MIX2": "0"}), "b2": ("base", {})}
HIPLOG = "hc mix: hyper-connection mixer in two kernels, HIP"
LOGL = []


def log(s):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), s)
    print(s, flush=True)
    LOGL.append(s)


def run(cmd, logf, cwd=None, env=None, timeout=None):
    with open(logf, "a", encoding="utf-8", errors="replace") as f:
        f.write("$ %s\n" % " ".join(cmd)); f.flush()
        try:
            return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n"); return 124


def fetch(url, dest, want=None):
    t0 = time.time(); err = ""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(15):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if want and have == want:
            break
        if want and have > want:
            os.remove(dest); have = 0
        hdr = {"User-Agent": "curl/8.5.0"}
        if have:
            hdr["Range"] = "bytes=%d-" % have
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=120) as r:
                if have and r.status != 206:
                    have = 0
                with open(dest, "ab" if have else "wb") as f:
                    shutil.copyfileobj(r, f, 16 << 20)
            if want is None or os.path.getsize(dest) == want:
                break
            err = "short read %d of %s" % (os.path.getsize(dest), want)
        except Exception as ex:  # noqa: BLE001
            err = repr(ex)
        time.sleep(min(60, 5 * (attempt + 1)))
    got = os.path.getsize(dest) if os.path.exists(dest) else -1
    ok = want is None or got == want
    return ok, "%s %s %d bytes %.0f s %s" % ("ok" if ok else "FAILED", os.path.basename(dest), got, time.time() - t0, err)


def model_path(W, m):
    return os.path.join(W, "models", MODELS[m][2][0][0].replace("/", os.sep))


# ---------------------------------------------------------------- build
def hip_env(W, OUT):
    """(env, cmake flags) for a gfx1151 HIP build: /opt/rocm on Linux, TheRock pip wheels on Windows."""
    env = dict(os.environ)
    if not WIN:
        R = "/opt/rocm"
        env.update({"HIPCXX": R + "/llvm/bin/clang", "HIP_PATH": R, "ROCM_PATH": R, "PATH": R + "/bin:" + env.get("PATH", "")})
        r = subprocess.run(["hipconfig", "--version"], capture_output=True, text=True, env=env)
        log("hipconfig %s" % (r.stdout.strip() or r.stderr.strip()))
        return env, ["-DCMAKE_HIP_COMPILER=" + R + "/llvm/bin/clang", "-DCMAKE_PREFIX_PATH=" + R, "-DBUILD_SHARED_LIBS=OFF",
                     "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", "-DCMAKE_EXE_LINKER_FLAGS=-no-pie"]
    py = sys.executable
    V = os.path.join(W, "venv")
    t0 = time.time()
    subprocess.call([py, "-m", "venv", V])
    VP = os.path.join(V, "Scripts", "python.exe")
    rc = run([VP, "-m", "pip", "install", "-q", "--index-url", "https://rocm.nightlies.amd.com/v2/gfx1151/", "rocm[libraries,devel]"],
             os.path.join(OUT, "therock_pip.log"), timeout=2400)
    if rc:
        log("FATAL TheRock pip rc=%d" % rc); return None
    run([os.path.join(V, "Scripts", "rocm-sdk.exe"), "init"], os.path.join(OUT, "therock_init.log"), timeout=1800)
    R = subprocess.run([os.path.join(V, "Scripts", "rocm-sdk.exe"), "path", "--root"], capture_output=True, text=True).stdout.strip()
    log("TheRock %.0f s, root %s" % (time.time() - t0, R))
    r = subprocess.run([VP, "-m", "pip", "list"], capture_output=True, text=True)
    log("pip: " + " ".join(l.strip() for l in r.stdout.splitlines() if "rocm" in l.lower()))
    clang = os.path.join(R, "lib", "llvm", "bin", "clang.exe"); clangxx = os.path.join(R, "lib", "llvm", "bin", "clang++.exe")
    if not os.path.exists(clang):
        log("FATAL no clang at %s" % clang); return None
    vc = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Microsoft Visual Studio", "2022", "BuildTools", "VC", "Auxiliary", "Build", "vcvars64.bat")
    vsw = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if os.path.exists(vsw):
        p = subprocess.run([vsw, "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
        if p and os.path.exists(os.path.join(p, "VC", "Auxiliary", "Build", "vcvars64.bat")):
            vc = os.path.join(p, "VC", "Auxiliary", "Build", "vcvars64.bat")
    out = subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True, shell=True).stdout
    for l in out.splitlines():
        if "=" in l:
            k, v = l.split("=", 1); env[k] = v
    ocml = glob.glob(os.path.join(R, "**", "ocml.bc"), recursive=True)
    if not ocml:
        log("FATAL no ocml.bc"); return None
    bc = os.path.dirname(ocml[0])
    env.update({"HIP_PATH": R, "ROCM_PATH": R, "HIP_PLATFORM": "amd", "HIP_DEVICE_LIB_PATH": bc,
                "PATH": os.path.join(R, "bin") + ";" + os.path.join(R, "lib", "llvm", "bin") + ";" + env.get("PATH", "")})
    hfl = "--rocm-path=%s --rocm-device-lib-path=%s -Wno-unused-command-line-argument" % (R.replace("\\", "/"), bc.replace("\\", "/"))
    env["HC_ROCM_ROOT"] = R
    return env, ["-DCMAKE_C_COMPILER=" + clang, "-DCMAKE_CXX_COMPILER=" + clangxx, "-DCMAKE_HIP_COMPILER=" + clangxx,
                 "-DCMAKE_PREFIX_PATH=" + R, "-DROCM_DIR=" + R, "-DCMAKE_CXX_FLAGS=" + hfl, "-DCMAKE_HIP_FLAGS=" + hfl, "-DBUILD_SHARED_LIBS=OFF"]


TARGETS = ["llama-server", "llama-bench", "llama-perplexity", "test-backend-ops", "hcbench"]


def prep(ns):
    W = ns.work; OUT = os.path.join(W, "out")
    for d in (OUT, os.path.join(W, "models"), os.path.join(W, "bins")):
        os.makedirs(d, exist_ok=True)
    ex = cf.ThreadPoolExecutor(max_workers=4)
    futs = []
    for m in [x for x in ns.models.split(",") if x]:
        repo, rev, files = MODELS[m]
        for fn, size in files:
            futs.append(ex.submit(fetch, HF % (repo, rev, fn), os.path.join(W, "models", fn.replace("/", os.sep)), size))
    r = hip_env(W, OUT)
    if r is None:
        sys.exit(1)
    env, extra = r
    S = os.path.join(W, "src"); B = os.path.join(W, "build")
    os.makedirs(S, exist_ok=True)
    import tarfile
    with tarfile.open(os.path.join(HERE, "src", "base.tar.xz")) as tf:
        tf.extractall(S)
    # the timing harness, identical in both arms
    shutil.copytree(os.path.join(HERE, "hcbench"), os.path.join(S, "hcbench"), dirs_exist_ok=True)
    with open(os.path.join(S, "CMakeLists.txt"), "a", encoding="utf-8", newline="\n") as f:
        f.write("\nadd_subdirectory(hcbench)\n")
    for c in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A"],
              ["-c", "user.name=ci", "-c", "user.email=ci@localhost", "commit", "-qm", "base"]):
        subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    tgt = os.environ.get("HC_GPU_TARGET", "gfx1151")
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_HIP=ON", "-DAMDGPU_TARGETS=" + tgt, "-DGPU_TARGETS=" + tgt,
             "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF",
             "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON"] + extra
    if run(["cmake", "-S", S, "-B", B] + flags, os.path.join(OUT, "cmake.log"), env=env):
        log("FATAL configure"); sys.exit(1)
    bins = {}
    for arm in ("base", "pin"):
        if arm == "pin":
            p = os.path.join(HERE, "src", "pin.diff")
            if subprocess.call(["git", "-C", S, "apply", "--whitespace=nowarn", p]):
                log("FATAL pin.diff does not apply"); break
            log("pin.diff sha256 %s" % hashlib.sha256(open(p, "rb").read()).hexdigest()[:16])
        t = time.time()
        if run(["cmake", "--build", B, "--target"] + os.environ.get("HC_TARGETS", " ".join(TARGETS)).split() + ["-j", os.environ.get("HC_JOBS", str(os.cpu_count() or 16))], os.path.join(OUT, "build_%s.log" % arm), env=env):
            log("FATAL build %s" % arm); continue
        d = os.path.join(W, "bins", arm)
        shutil.copytree(os.path.join(B, "bin"), d, dirs_exist_ok=True)
        if WIN:
            for dll in glob.glob(os.path.join(env["HC_ROCM_ROOT"], "bin", "*.dll")):
                shutil.copy2(dll, d)
        log("built %s in %.0f s" % (arm, time.time() - t))
        bins[arm] = d
    if WIN:
        for name in ("rocblas", "hipblaslt"):
            libs = [p for p in glob.glob(os.path.join(env["HC_ROCM_ROOT"], "**", name, "library"), recursive=True) if os.path.isdir(p)]
            if libs:
                bins["_%s" % name] = libs[0]
    json.dump(bins, open(os.path.join(W, "bins.json"), "w", encoding="utf-8"), indent=1)
    for f in futs:
        ok, msg = f.result(); log(msg)
    open(os.path.join(OUT, "prep.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
    sys.exit(0 if len([k for k in bins if not k.startswith("_")]) == 2 else 1)


# ---------------------------------------------------------------- run
def arm_bin(arm):
    return ARM_ENV[arm][0] if arm in ARM_ENV else arm


BINS = {}


def arm_env(arm):
    e = dict(os.environ)
    if BINS.get("_rocblas"):
        e["ROCBLAS_TENSILE_LIBPATH"] = BINS["_rocblas"]
    if BINS.get("_hipblaslt"):
        e["HIPBLASLT_TENSILE_LIBPATH"] = BINS["_hipblaslt"]
    e.update(ARM_ENV.get(arm, ("", {}))[1])
    return e


def bin_of(arm, tool):
    return os.path.join(BINS[arm_bin(arm)], tool + EXE)


def port_free(port):
    import socket
    s = socket.socket()
    try:
        s.bind(("127.0.0.1", port)); return True
    except OSError:
        return False
    finally:
        s.close()


def http(url, body=None, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Server:
    def __init__(self, exe, args, logf, port=18661, env=None):
        self.port = port
        while not port_free(self.port):
            self.port += 1
        self.logf = logf
        self.f = open(logf, "w", encoding="utf-8", errors="replace")
        cmd = [exe] + args + ["--host", "127.0.0.1", "--port", str(self.port), "-np", "1", "--no-webui"]
        self.f.write("$ %s\n" % " ".join(cmd)); self.f.flush()
        self.p = subprocess.Popen(cmd, stdout=self.f, stderr=subprocess.STDOUT, cwd=os.path.dirname(exe), env=env)
        self.ok = False
        t0 = time.time()
        while time.time() - t0 < 900:
            if self.p.poll() is not None:
                return
            try:
                if http("http://127.0.0.1:%d/health" % self.port, timeout=5).get("status") == "ok":
                    self.ok = True; return
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)

    def stop(self):
        try:
            self.p.terminate(); self.p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.p.kill()
        self.f.close()

    def hiplog(self):
        return open(self.logf, encoding="utf-8", errors="replace").read().count(HIPLOG)


NCMOE = os.environ.get("HC_NCMOE", "0")  # experts of the first N layers on the CPU (GPUs with less memory than the model)


def model_args(W, m):
    return ["-m", model_path(W, m), "-ngl", "999", "-fa", "on"] + (["--n-cpu-moe", NCMOE] if NCMOE != "0" else [])


def ops_phase(OUT):
    for arm in ("pin", "kill", "base"):
        f = os.path.join(OUT, "ops_%s.txt" % arm)
        t = time.time()
        rc = run([bin_of(arm, "test-backend-ops"), "test", "-b", "ROCm0", "-o", "HC_MIX2"], f, timeout=3600, env=arm_env(arm))
        txt = open(f, encoding="utf-8", errors="replace").read()
        fails = [l.strip() for l in txt.splitlines() if "FAIL" in l and "[" in l]
        oks = [l for l in txt.splitlines() if "HC_MIX2" in l and "OK" in l]
        summ = [l.strip() for l in txt.splitlines() if "tests passed" in l]
        row = {"arm": arm, "rc": rc, "ok_lines": len(oks), "fail_lines": len(fails), "summary": summ, "hip_log": txt.count(HIPLOG), "s": round(time.time() - t)}
        with open(os.path.join(OUT, "ops.jsonl"), "a", encoding="utf-8") as fo:
            fo.write(json.dumps(row) + "\n")
        log("ops %s: %s" % (arm, json.dumps(row)))


def hcb_phase(OUT, rounds):
    arms = ["base", "pin", "kill", "b2"]
    for rd in range(rounds):
        order = arms[rd % len(arms):] + arms[:rd % len(arms)]
        if rd % 2:
            order = order[::-1]
        for arm in order:
            for ty in ("q8_0", "q5_k"):
                nts = [str(i) for i in range(1, 9)] if ty == "q8_0" else ["1", "4"]
                r = subprocess.run([bin_of(arm, "hcbench"), "80", "40", ty] + nts, capture_output=True, text=True, timeout=1800, env=arm_env(arm))
                n = 0
                for l in r.stdout.splitlines():
                    try:
                        j = json.loads(l)
                    except ValueError:
                        continue
                    j.update({"arm": arm, "round": rd, "hip_log": r.stderr.count(HIPLOG), "dev": [l for l in r.stderr.splitlines() if l.startswith("device")][:1]})
                    with open(os.path.join(OUT, "hcb.jsonl"), "a", encoding="utf-8") as fo:
                        fo.write(json.dumps(j) + "\n")
                    n += 1
                if not n:
                    log("hcb %s %s rc=%d %s" % (arm, ty, r.returncode, r.stderr[-300:]))
        log("hcb round %d done" % rd)


def kld_phase(W, OUT, m):
    wiki = os.path.join(HERE, "wiki.test.raw")
    # against a CPU-only reference (-dev none): how far base and pin each are from it
    ref_f = os.path.join(W, "kld_%s_cpu.bin" % m)
    common = ["-m", model_path(W, m), "-f", wiki, "-c", "128", "-b", "128", "-ub", "1", "--chunks", "60"]
    t = time.time()
    rc = run([bin_of("base", "llama-perplexity")] + common + ["-dev", "none", "-ngl", "0", "--kl-divergence-base", ref_f], os.path.join(OUT, "kld_cpu_ref.log"), timeout=5400, env=arm_env("base"))
    log("kld cpu reference rc=%d %.0f s" % (rc, time.time() - t))
    if rc == 0:
        for arm in ("base", "pin", "kill"):
            lf = os.path.join(OUT, "kld_cpu_%s.log" % arm)
            rc = run([bin_of(arm, "llama-perplexity")] + common + ["-ngl", "999", "-fa", "on", "--kl-divergence-base", ref_f, "--kl-divergence"], lf, timeout=3600, env=arm_env(arm))
            txt = open(lf, encoding="utf-8", errors="replace").read()
            keep = [l.strip() for l in txt.splitlines() if l.startswith(("Maximum KLD", "Same top p", "Mean PPL(Q)  ", "Mean PPL(base)", "Mean    KLD", "99.9%   KLD", "Median  KLD", "RMS Δp"))]
            row = {"ub": "1 vs CPU", "arm": arm, "rc": rc, "lines": keep, "hip_log": txt.count(HIPLOG)}
            with open(os.path.join(OUT, "kld.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            log("kld vs cpu %s rc=%d %s" % (arm, rc, " ; ".join(keep)))
        try:
            os.remove(ref_f)
        except OSError:
            pass
    for ub in ("1", "4"):
        base_f = os.path.join(W, "kld_%s_ub%s.bin" % (m, ub))
        common = model_args(W, m) + ["-f", wiki, "-c", "128", "-b", "128", "-ub", ub, "--chunks", "60"]
        t = time.time()
        rc = run([bin_of("base", "llama-perplexity")] + common + ["--kl-divergence-base", base_f], os.path.join(OUT, "kld_ub%s_base.log" % ub), timeout=3600, env=arm_env("base"))
        log("kld ub%s base rc=%d %.0f s" % (ub, rc, time.time() - t))
        if rc:
            continue
        for arm in ("pin", "kill"):
            lf = os.path.join(OUT, "kld_ub%s_%s.log" % (ub, arm))
            t = time.time()
            rc = run([bin_of(arm, "llama-perplexity")] + common + ["--kl-divergence-base", base_f, "--kl-divergence"], lf, timeout=3600, env=arm_env(arm))
            txt = open(lf, encoding="utf-8", errors="replace").read()
            keep = [l.strip() for l in txt.splitlines() if l.startswith(("Maximum KLD", "Same top p", "Mean PPL(Q)  ", "Mean PPL(base)", "Mean    KLD", "99.9%   KLD", "Median  KLD", "RMS Δp"))]
            row = {"ub": ub, "arm": arm, "rc": rc, "lines": keep, "hip_log": txt.count(HIPLOG), "s": round(time.time() - t)}
            with open(os.path.join(OUT, "kld.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            log("kld ub%s %s rc=%d hiplog=%d %s" % (ub, arm, rc, row["hip_log"], " ; ".join(keep)))
        try:
            os.remove(base_f)
        except OSError:
            pass


def bench_phase(W, OUT, m, rounds):
    arms = ["base", "pin", "kill", "b2"]
    for rd in range(rounds):
        order = arms[rd % len(arms):] + arms[:rd % len(arms)]
        if rd % 2:
            order = order[::-1]
        for arm in order:
            args = [bin_of(arm, "llama-bench"), "-m", model_path(W, m), "-ngl", "999", "-fa", "1", "-p", "0", "-n", "128", "-d", os.environ.get("HC_BENCH_DEPTHS", "0,16384"), "-r", "2", "-o", "jsonl"] + (["-ncmoe", NCMOE] if NCMOE != "0" else [])
            r = subprocess.run(args, capture_output=True, text=True, cwd=os.path.dirname(args[0]), timeout=3600, env=arm_env(arm))
            res = {}
            for l in r.stdout.splitlines():
                try:
                    j = json.loads(l)
                except ValueError:
                    continue
                res["tg_d%d" % j.get("n_depth", 0)] = j.get("avg_ts")
            row = {"model": m, "round": rd, "arm": arm, "rc": r.returncode, "hip_log": r.stderr.count(HIPLOG), **res}
            if r.returncode:
                row["err"] = (r.stderr or "")[-400:]
            with open(os.path.join(OUT, "bench.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log("bench r%d %s rc=%d %s" % (rd, arm, r.returncode, res))


PROMPT0 = "The history of the lighthouse on the northern cape begins in 1821, when"


def ctx_phase(W, OUT, m, rounds):
    """llama-server greedy decode at depth 0 and 16k, plain and MTP3; one server per (round, arm, cfg), rotated."""
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()
    arms = ["base", "pin", "kill", "b2"]
    toks = None
    for rd in range(rounds):
        order = arms[rd % len(arms):] + arms[:rd % len(arms)]
        if rd % 2:
            order = order[::-1]
        for arm in order:
            for cname, extra in (("plain", []), ("mtp3", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])):
                s = Server(bin_of(arm, "llama-server"), model_args(W, m) + ["-c", "20480"] + extra,
                           os.path.join(OUT, "ctx_%s_%s_r%d.log" % (cname, arm, rd)), env=arm_env(arm))
                row = {"model": m, "cfg": cname, "arm": arm, "round": rd, "loaded": s.ok}
                if s.ok:
                    try:
                        if toks is None:
                            toks = http("http://127.0.0.1:%d/tokenize" % s.port, {"content": wiki})["tokens"]
                            log("wiki tokens: %d" % len(toks))
                        http("http://127.0.0.1:%d/completion" % s.port, {"prompt": "Hello", "n_predict": 8, "temperature": 0, "top_k": 1, "cache_prompt": False})
                        for tag, n in (("d0", None), ("d16k", 16384)):
                            pr = PROMPT0 if n is None else toks[:n]
                            r = http("http://127.0.0.1:%d/completion" % s.port,
                                     {"prompt": pr, "n_predict": 128, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False})
                            tm = r.get("timings", {})
                            row[tag] = {"tg": tm.get("predicted_per_second"), "n": tm.get("predicted_n"), "pp": tm.get("prompt_per_second"),
                                        "pn": tm.get("prompt_n"), "draft": tm.get("draft_n"), "acc": tm.get("draft_n_accepted"),
                                        "md5": hashlib.md5(r["content"].encode("utf-8")).hexdigest()}
                    except Exception as ex:  # noqa: BLE001
                        row["error"] = repr(ex)
                row["crashed"] = s.p.poll() is not None and s.ok
                s.stop()
                row["hip_log"] = s.hiplog()
                with open(os.path.join(OUT, "ctx.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                log("ctx %s r%d %s: %s hiplog=%d" % (cname, rd, arm, " ".join("%s=%.2f(%s,%s)" % (t, row[t]["tg"] or 0, row[t]["md5"][:8], row[t]["pn"])
                                                                 for t in ("d0", "d16k") if t in row) or row.get("error", "no load"), row["hip_log"]))


def med3(v):
    import statistics as st
    return (st.median(v), min(v), max(v), len(v))


def summarize(OUT):
    lines = []

    def load(name):
        try:
            return [json.loads(l) for l in open(os.path.join(OUT, name), encoding="utf-8")]
        except OSError:
            return []
    for r in load("ops.jsonl"):
        lines.append("ops %s: rc=%d ok=%d fail=%d hiplog=%d %s" % (r["arm"], r["rc"], r["ok_lines"], r["fail_lines"], r["hip_log"], " | ".join(r["summary"])))
    rows = load("hcb.jsonl")
    for ty in sorted({r["type_up"] for r in rows}):
        for nt in sorted({r["nt"] for r in rows if r["type_up"] == ty}):
            med = {}
            for a in ("base", "b2", "pin", "kill"):
                v = [r["us_per_mix_med"] for r in rows if r["type_up"] == ty and r["nt"] == nt and r["arm"] == a]
                if v:
                    med[a] = med3(v)
            cs = {a: sorted({"%.4f" % r["checksum"] for r in rows if r["type_up"] == ty and r["nt"] == nt and r["arm"] == a}) for a in med}
            if "base" in med:
                b0 = med["base"][0]
                lines.append("hcb %s nt=%d us/mix: " % (ty, nt) + " ".join("%s=%.2f[%.2f-%.2f](%+.1f%%)" % (a, *med[a][:3], 100 * (med[a][0] / b0 - 1)) for a in med)
                             + " | checksum " + " ".join("%s=%s" % (a, ",".join(cs[a])) for a in cs))
    for r in load("kld.jsonl"):
        lines.append("kld ub%s %s: rc=%d hiplog=%d %s" % (r["ub"], r["arm"], r["rc"], r["hip_log"], " ; ".join(r["lines"])))
    brows = load("bench.jsonl")
    for t in ("tg_d0", "tg_d16384"):
        med = {}
        for a in ("base", "b2", "pin", "kill"):
            v = [r[t] for r in brows if r["arm"] == a and r.get(t)]
            if v:
                med[a] = med3(v)
        if "base" in med:
            b0 = med["base"][0]
            lines.append("bench %s t/s: " % t + " ".join("%s=%.2f[%.2f-%.2f]n%d(%+.2f%%)" % (a, *med[a], 100 * (med[a][0] / b0 - 1)) for a in med))
    crows = load("ctx.jsonl")
    for cfg in ("plain", "mtp3"):
        for t in ("d0", "d16k"):
            med = {}
            for a in ("base", "b2", "pin", "kill"):
                v = [r[t]["tg"] for r in crows if r["cfg"] == cfg and r["arm"] == a and r.get(t, {}).get("tg")]
                if v:
                    med[a] = med3(v)
            if "base" in med:
                b0 = med["base"][0]
                md5s = {a: sorted({r[t]["md5"][:8] for r in crows if r["cfg"] == cfg and r["arm"] == a and r.get(t)}) for a in med}
                acc = {a: sorted({"%s/%s" % (r[t]["acc"], r[t]["draft"]) for r in crows if r["cfg"] == cfg and r["arm"] == a and r.get(t)}) for a in med}
                hl = {a: sorted({r["hip_log"] for r in crows if r["cfg"] == cfg and r["arm"] == a}) for a in med}
                lines.append("server %s %s t/s: " % (cfg, t) + " ".join("%s=%.2f[%.2f-%.2f]n%d(%+.2f%%)" % (a, *med[a], 100 * (med[a][0] / b0 - 1)) for a in med)
                             + " | md5 " + " ".join("%s=%s" % (a, ",".join(md5s[a])) for a in md5s)
                             + (" | acc " + " ".join("%s=%s" % (a, ",".join(acc[a])) for a in acc) if cfg == "mtp3" else "")
                             + " | hiplog " + " ".join("%s=%s" % (a, hl[a]) for a in hl))
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def runp(ns):
    W = ns.work; OUT = os.path.join(W, "out")
    os.makedirs(OUT, exist_ok=True)
    BINS.update(json.load(open(os.path.join(W, "bins.json"), encoding="utf-8")))
    phases = ns.phases.split(",")
    r = subprocess.run([bin_of("base", "llama-server"), "--list-devices"], capture_output=True, text=True, timeout=300, env=arm_env("base"))
    devs = [l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip().startswith("ROCm")]
    log("devices: %s" % devs)
    if not devs:
        log("FATAL no ROCm device (would silently run on the CPU)"); sys.exit(2)
    m = "q4"
    have_model = all(os.path.exists(os.path.join(W, "models", fn.replace("/", os.sep))) and os.path.getsize(os.path.join(W, "models", fn.replace("/", os.sep))) == sz
                     for fn, sz in MODELS[m][2])
    if not have_model:
        log("model %s missing or short" % m)
    if "ops" in phases:
        ops_phase(OUT)
    if "hcb" in phases:
        hcb_phase(OUT, ns.rounds)
    if have_model and "kld" in phases:
        kld_phase(W, OUT, m)
    if have_model and "ctx" in phases:
        ctx_phase(W, OUT, m, ns.rounds)
    if have_model and "bench" in phases:
        bench_phase(W, OUT, m, ns.rounds)
    summarize(OUT)
    open(os.path.join(OUT, "run.txt"), "a", encoding="utf-8").write("\n".join(LOGL) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "summ"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--models", default="q4")
    ap.add_argument("--phases", default="ops,hcb,kld,bench,ctx")
    ap.add_argument("--rounds", type=int, default=3)
    ns = ap.parse_args()
    if ns.cmd == "prep":
        prep(ns)
    elif ns.cmd == "summ":
        summarize(os.path.join(ns.work, "out"))
    else:
        runp(ns)


if __name__ == "__main__":
    main()
