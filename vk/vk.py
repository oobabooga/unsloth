#!/usr/bin/env python3
"""Vulkan pin candidates on gfx1151 (Linux RADV and Windows AMD driver): base = our merged pin tree (b13121 + pins +
reconcile_op_count), arms = base + upstream Vulkan patches. Cross-platform (Linux bash runner / Windows PowerShell runner).

  vk.py prep --work W            Vulkan SDK, source, incremental builds of every arm, model downloads (threads)
  vk.py run  --work W --phases ops,md5,kld,bench

g13 round 54 item 1 (GGML_VK_MOE_TILE_EXPERT). Builds: base = composed round-12 tree 3104d3b89151 (pin-set acf31307),
p = base + p.patch (per-expert MUL_MAT_ID tile selection + narrow-N cm1 tile, env-gated; the shader dead-column skip is
unconditional). Arms: base, p0 (p, env unset), p1 (p, GGML_VK_MOE_TILE_EXPERT=1), b2 (base again, A/A).
Outputs under W/out: build_*.log, ops_<arm>_<op>.txt, md5.jsonl, kld.jsonl, bench.jsonl, summary.txt.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, platform, shutil, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = platform.system() == "Windows"
EXE = ".exe" if WIN else ""
SDKVER = "1.4.363.1"
ARMS = {"base": [], "p": ["p.patch"]}
HF = "https://huggingface.co/unsloth/%s/resolve/%s/%s"
MODELS = {  # name: (repo, rev, [(file, size)], extra args)
    "q38": ("Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", [("Qwen3.8-27B-UD-Q4_K_XL.gguf", 17659407264)]),
    "ink": ("Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", [("Inkling-2-Mini-UD-Q4_K_XL.gguf", 17629760736)]),
    "q4": ("Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
           [("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144),
            ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240)]),
    "q4x": ("Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
            [("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", 20516282464),
             ("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", 11520258240)]),
    "q36": ("Qwen3.6-35B-A3B-GGUF", "a483e9e6cbd595906af30beda3187c2663a1118c", [("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", 22360456160)]),
    "q4n": ("Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
            [("UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf", 21581766752),
             ("UD-IQ4_NL/Qwen4-35B-A3B-UD-IQ4_NL-00002-of-00002.gguf", 11520258240)]),
    "q36n": ("Qwen3.6-35B-A3B-GGUF", "a483e9e6cbd595906af30beda3187c2663a1118c", [("Qwen3.6-35B-A3B-UD-IQ4_NL.gguf", 18040888288)]),
    "gemn": ("gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", [("gemma-4-26B-A4B-it-UD-IQ4_NL.gguf", 13613037280)]),
    "gem": ("gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841", [("gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", 17010980576)]),
    "fn": ("Qwen3.8-Flash-Next-GGUF", "f5d175de2cf7f720d45d6064019a81fcf056e986",
           [("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00001-of-00003.gguf", 10946618),
            ("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00002-of-00003.gguf", 37568095648),
            ("UD-IQ1_S/Qwen3.8-Flash-Next-UD-IQ1_S-00003-of-00003.gguf", 28800138432)]),
}
ORDER = ["q4", "q4x", "q36", "q38", "ink", "gem", "fn"]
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
        hdr = {"User-Agent": "curl/8.5.0"}  # sdk.lunarg.com answers 403 to the default Python-urllib agent
        if have:
            hdr["Range"] = "bytes=%d-" % have
        req = urllib.request.Request(url, headers=hdr)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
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


def download_models(W, names):
    ex = cf.ThreadPoolExecutor(max_workers=4)
    futs = []
    for m in names:
        repo, rev, files = MODELS[m]
        for fn, size in files:
            futs.append(ex.submit(fetch, HF % (repo, rev, fn), os.path.join(W, "models", fn.replace("/", os.sep)), size))
    return futs


# ---------------------------------------------------------------- build
def vk_env(W, OUT):
    env = dict(os.environ)
    V = os.path.join(W, "vksdk")
    if WIN:
        inst = os.path.join(W, "vksdk.exe")
        if not os.path.exists(os.path.join(V, "Bin", "glslc.exe")):
            ok, msg = fetch("https://sdk.lunarg.com/sdk/download/%s/windows/vulkansdk-windows-X64-%s.exe" % (SDKVER, SDKVER), inst)
            log("sdk download " + msg)
            rc = run([inst, "--root", V, "--accept-licenses", "--default-answer", "--confirm-command", "install"],
                     os.path.join(OUT, "sdk_install.log"), timeout=1200)
            log("sdk install rc=%d" % rc)
        if not os.path.exists(os.path.join(V, "Bin", "glslc.exe")):
            log("FATAL no glslc in %s" % V); return None
        vc = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Microsoft Visual Studio", "2022",
                          "BuildTools", "VC", "Auxiliary", "Build", "vcvars64.bat")
        vsw = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Microsoft Visual Studio", "Installer", "vswhere.exe")
        if os.path.exists(vsw):
            p = subprocess.run([vsw, "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
            if p and os.path.exists(os.path.join(p, "VC", "Auxiliary", "Build", "vcvars64.bat")):
                vc = os.path.join(p, "VC", "Auxiliary", "Build", "vcvars64.bat")
        log("vcvars " + vc)
        out = subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True, shell=True).stdout
        for l in out.splitlines():
            if "=" in l:
                k, v = l.split("=", 1); env[k] = v
        env["VULKAN_SDK"] = V
        env["PATH"] = os.path.join(V, "Bin") + ";" + env.get("PATH", "")
        return env, ["-DCMAKE_PREFIX_PATH=" + V]
    if not os.path.exists(os.path.join(V, "x86_64", "bin", "glslc")):
        os.makedirs(V, exist_ok=True)
        ok, msg = fetch("https://sdk.lunarg.com/sdk/download/%s/linux/vulkansdk-linux-x86_64-%s.tar.xz" % (SDKVER, SDKVER), os.path.join(W, "vksdk.tar.xz"))
        log("sdk download " + msg)
        subprocess.call(["tar", "xJf", os.path.join(W, "vksdk.tar.xz"), "-C", V, "--strip-components=1"])
        if os.path.exists(os.path.join(W, "vksdk.tar.xz")):
            os.remove(os.path.join(W, "vksdk.tar.xz"))
    X = os.path.join(V, "x86_64")
    if not os.path.exists(os.path.join(X, "bin", "glslc")):
        log("FATAL no glslc"); return None
    env["VULKAN_SDK"] = X
    env["PATH"] = os.path.join(X, "bin") + ":" + env.get("PATH", "")
    return env, ["-DVulkan_LIBRARY=" + os.path.join(X, "lib", "VulkanLoader", "lib", "libvulkan.so"), "-DVulkan_INCLUDE_DIR=" + os.path.join(X, "include"), "-DCMAKE_PREFIX_PATH=" + X]


TARGETS = ["llama-server", "llama-bench", "llama-perplexity", "test-backend-ops"]


def prep(ns):
    W = ns.work; OUT = os.path.join(W, "out")
    for d in (OUT, os.path.join(W, "models"), os.path.join(W, "bins")):
        os.makedirs(d, exist_ok=True)
    names = [m for m in ns.models.split(",") if m]
    futs = download_models(W, names)
    r = vk_env(W, OUT)
    if r is None:
        sys.exit(1)
    env, extra = r
    S = os.path.join(W, "src"); B = os.path.join(W, "build")
    os.makedirs(S, exist_ok=True)
    import tarfile
    with tarfile.open(os.path.join(HERE, "src", "base.tar.xz")) as tf:
        tf.extractall(S)
    for c in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A"],
              ["-c", "user.name=ci", "-c", "user.email=ci@localhost", "commit", "-qm", "base"]):
        subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DGGML_CCACHE=OFF", "-DLLAMA_CURL=OFF",
             "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON"] + extra
    if not WIN:
        flags += ["-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    else:
        flags += ["-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl"]
    if run(["cmake", "-S", S, "-B", B] + flags, os.path.join(OUT, "cmake.log"), env=env):
        log("FATAL configure"); sys.exit(1)
    bins = {}
    for arm in [a for a in ns.arms.split(",") if a]:
        subprocess.call(["git", "-C", S, "checkout", "-q", "--", "."]); subprocess.call(["git", "-C", S, "clean", "-qfd"])
        ok = True
        for p in ARMS[arm]:
            if subprocess.call(["git", "-C", S, "apply", "--whitespace=nowarn", os.path.join(HERE, "src", p)]):
                log("FATAL %s does not apply for %s" % (p, arm)); ok = False
        if not ok:
            continue
        t = time.time()
        if run(["cmake", "--build", B, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_%s.log" % arm), env=env):
            log("FATAL build %s" % arm); continue
        d = os.path.join(W, "bins", arm)
        shutil.copytree(os.path.join(B, "bin"), d, dirs_exist_ok=True)
        if not WIN:
            for root, _, files in os.walk(B):
                for f in files:
                    if ".so" in f and not os.path.exists(os.path.join(d, f)):
                        shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
        log("built %s in %.0f s" % (arm, time.time() - t))
        bins[arm] = d
    subprocess.call(["git", "-C", S, "checkout", "-q", "--", "."])
    json.dump(bins, open(os.path.join(W, "bins.json"), "w", encoding="utf-8"), indent=1)
    if "base" in bins:
        r = subprocess.run([os.path.join(bins["base"], "llama-server" + EXE), "--list-devices"], capture_output=True, text=True, timeout=120)
        log("devices: " + " | ".join(l.strip() for l in (r.stdout + r.stderr).splitlines() if "Vulkan" in l)[:500])
    oks = []
    for f in futs:
        ok, msg = f.result(); log(msg); oks.append(ok)
    open(os.path.join(OUT, "prep.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
    sys.exit(0 if bins else 1)


# ---------------------------------------------------------------- run
ARM_ENV = {"p0": ("p", {}), "p1": ("p", {"GGML_VK_MOE_TILE_EXPERT": "1"})}
ENGAGE = "GGML_VK_MOE_TILE_EXPERT=1 active"


def arm_bin(arm):
    return "base" if arm == "b2" else ARM_ENV[arm][0] if arm in ARM_ENV else arm


def arm_env(arm):
    e = dict(os.environ)
    e.pop("GGML_VK_MOE_TILE_EXPERT", None)
    e.update(ARM_ENV.get(arm, ("", {}))[1])
    return e


def bin_of(bins, arm, tool):
    return os.path.join(bins[arm_bin(arm)], tool + EXE)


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
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


class Server:
    def __init__(self, exe, args, logf, port=18651, env=None):
        self.port = port
        while not port_free(self.port):
            self.port += 1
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

    def complete(self, prompt, n):
        return http("http://127.0.0.1:%d/completion" % self.port,
                    {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False})

    def stop(self):
        try:
            self.p.terminate(); self.p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.p.kill()
        self.f.close()


def model_args(W, m, spill):
    a = ["-m", model_path(W, m), "-ngl", "999", "-fa", "on"]
    if spill.get(m):
        a += ["--n-cpu-moe", str(spill[m])]
    return a


def fit_model(W, bins, m, OUT, spill):
    """Find a config that loads: all on the GPU, else spill experts (recorded)."""
    for n in (0, 16, 32, 48):
        spill[m] = n
        s = Server(bin_of(bins, "base", "llama-server"), model_args(W, m, spill) + ["-c", "20480"], os.path.join(OUT, "fit_%s_%d.log" % (m, n)))
        ok = s.ok
        if ok:
            try:
                s.complete("Hello", 4)
            except Exception as ex:  # noqa: BLE001
                ok = False; log("fit %s n_cpu_moe=%d request failed %r" % (m, n, ex))
        s.stop()
        if ok:
            log("fit %s: n_cpu_moe=%d" % (m, n)); return True
    log("fit %s: no config loads" % m); spill.pop(m, None)
    return False


PROMPT0 = "The history of the lighthouse on the northern cape begins in 1821, when"


def md5_phase(W, bins, arms, models, OUT, spill, rows):
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()
    p16 = wiki[:62000] + "\n\nSummary of the text above, in three sentences:"
    for mi, m in enumerate(models):
        cfgs = [("plain", [])]
        if False:
            cfgs.append(("mtp3", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]))
        order = arms[mi % len(arms):] + arms[:mi % len(arms)]
        for cname, extra in cfgs:
            for arm in order:
                s = Server(bin_of(bins, arm, "llama-server"), model_args(W, m, spill) + ["-c", "20480"] + extra,
                           os.path.join(OUT, "srv_%s_%s_%s.log" % (m, cname, arm)), env=arm_env(arm))
                row = {"model": m, "cfg": cname, "arm": arm, "loaded": s.ok, "n_cpu_moe": spill.get(m, 0)}
                if s.ok:
                    try:
                        for tag, pr, n in (("d0", PROMPT0, 128), ("d16k", p16, 128), ("d0b", PROMPT0, 128)):
                            r = s.complete(pr, n)
                            tm = r.get("timings", {})
                            row[tag] = {"md5": hashlib.md5(r["content"].encode("utf-8")).hexdigest(), "n": tm.get("predicted_n"),
                                        "tg": tm.get("predicted_per_second"), "pp": tm.get("prompt_per_second"),
                                        "pn": tm.get("prompt_n"), "draft": tm.get("draft_n"), "acc": tm.get("draft_n_accepted"),
                                        "head": r["content"][:80], "text": r["content"]}
                    except Exception as ex:  # noqa: BLE001
                        row["error"] = repr(ex)
                row["crashed"] = s.p.poll() is not None and s.ok
                s.stop()
                rows.append(row)
                with open(os.path.join(OUT, "md5.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                log("md5 %s %s %s: %s" % (m, cname, arm, " ".join("%s=%s/%.1f" % (k, row[k]["md5"][:8], row[k]["tg"] or 0)
                                                               for k in ("d0", "d16k", "d0b") if k in row) or row.get("error", "no load")))


def ops_phase(bins, arms, OUT):
    ops = {"base": "MUL_MAT,MUL_MAT_ID", "k": "MUL_MAT,MUL_MAT_ID", "kg": "MUL_MAT,MUL_MAT_ID",
           "g": "MUL_MAT,MUL_MAT_ID,ADD,MUL,ROPE,SOFT_MAX,GET_ROWS,SET_ROWS,CPY,RMS_NORM,GLU,FLASH_ATTN_EXT,ARGSORT,TOP_K",
           "f": "FLASH_ATTN_EXT", "f0": "FLASH_ATTN_EXT", "m": "MUL_MAT,MUL_MAT_ID,MUL_MAT_FUSION,MOE_DOWN_SUM,GLU,UNARY",
           "m0": "MUL_MAT_FUSION,MOE_DOWN_SUM", "i": "MUL_MAT,MUL_MAT_ID", "i0": "MUL_MAT,MUL_MAT_ID",
           "v": "MUL_MAT_ID,MUL_MAT_ID_FUSION,MUL_MAT_FUSION", "v0": "MUL_MAT_ID,MUL_MAT_ID_FUSION", "f6": "MUL_MAT_ID_FUSION"}
    if os.environ.get("VK_OPS_BASE"):
        ops["base"] = os.environ["VK_OPS_BASE"]
    for arm in arms:
        if arm == "b2":
            continue
        f = os.path.join(OUT, "perf_%s.txt" % arm)
        rc = run([bin_of(bins, arm, "test-backend-ops"), "perf", "-b", "Vulkan0", "-o", "MUL_MAT_ID"], f, timeout=2400, env=arm_env(arm))
        log("perf %s rc=%d" % (arm, rc))
        f = os.path.join(OUT, "ops_%s.txt" % arm)
        t = time.time()
        rc = run([bin_of(bins, arm, "test-backend-ops"), "test", "-b", "Vulkan0", "-o", "MUL_MAT_ID"], f, timeout=5400, env=arm_env(arm))
        txt = open(f, encoding="utf-8", errors="replace").read()
        fails = [l.strip() for l in txt.splitlines() if "FAIL" in l and "[" in l]
        summ = [l.strip() for l in txt.splitlines() if "tests passed" in l]
        log("ops %s rc=%d %.0f s: %s; %d FAIL lines" % (arm, rc, time.time() - t, " | ".join(summ)[:300], len(fails)))
        open(os.path.join(OUT, "ops_%s_fails.txt" % arm), "w", encoding="utf-8").write("\n".join(fails) + "\n")


def kld_phase(W, bins, arms, models, OUT, spill):
    wiki = os.path.join(HERE, "wiki.test.raw")
    for m in models:
        base_f = os.path.join(W, "kld_%s.bin" % m)
        common = model_args(W, m, spill) + ["-f", wiki, "-c", "512", "--chunks", "24", "-b", "512"]
        rc = run([bin_of(bins, "base", "llama-perplexity")] + common + ["--kl-divergence-base", base_f], os.path.join(OUT, "kld_%s_base.log" % m), timeout=1800)
        if rc:
            log("kld %s base rc=%d" % (m, rc)); continue
        for arm in arms:
            if arm in ("base",):
                continue
            lf = os.path.join(OUT, "kld_%s_%s.log" % (m, arm))
            rc = run([bin_of(bins, arm, "llama-perplexity")] + common + ["--kl-divergence-base", base_f, "--kl-divergence"], lf, timeout=1800, env=arm_env(arm))
            txt = open(lf, encoding="utf-8", errors="replace").read()
            keep = [l.strip() for l in txt.splitlines() if l.startswith(("Maximum KLD", "Same top p", "Mean PPL(Q)  ", "Mean    KLD", "99.9%   KLD"))]
            row = {"model": m, "arm": arm, "rc": rc, "lines": keep}
            with open(os.path.join(OUT, "kld.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log("kld %s %s rc=%d %s" % (m, arm, rc, " ; ".join(keep)))
        try:
            os.remove(base_f)
        except OSError:
            pass


def bench_phase(W, bins, arms, models, OUT, spill, rounds):
    for m in models:
        if m not in spill:
            continue
        for rd in range(rounds):
            order = arms[rd % len(arms):] + arms[:rd % len(arms)]
            if rd % 2:
                order = order[::-1]
            for arm in order:
                args = [bin_of(bins, arm, "llama-bench"), "-m", model_path(W, m), "-ngl", "999", "-fa", "1", "-ub", "512", "-b", "2048", "-p", os.environ.get("VK_BENCH_P", "512,8192"), "-n", "128", "-r", "2", "-o", "jsonl"]
                if spill.get(m):
                    args += ["-ncmoe", str(spill[m])]
                r = subprocess.run(args, capture_output=True, text=True, cwd=os.path.dirname(args[0]), timeout=1800, env=arm_env(arm))
                res = {}
                for l in r.stdout.splitlines():
                    try:
                        j = json.loads(l)
                    except ValueError:
                        continue
                    res["pp" if j.get("n_gen", 0) == 0 and j.get("n_prompt") == 512 else
                        ("pp%d" % j.get("n_prompt") if j.get("n_gen", 0) == 0 else "tg")] = j.get("avg_ts")
                row = {"model": m, "round": rd, "arm": arm, "rc": r.returncode, "engaged": (r.stderr or "").count(ENGAGE),
                       "neff": [l.split("n_eff=")[-1].strip(")\n ") for l in (r.stderr or "").splitlines() if ENGAGE in l], **res}
                if r.returncode:
                    row["err"] = (r.stderr or "")[-400:]
                with open(os.path.join(OUT, "bench.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                log("bench %s r%d %s rc=%d pp512=%s pp8192=%s tg=%s eng=%s" % (m, rd, arm, r.returncode, res.get("pp"), res.get("pp8192"), res.get("tg"), row["engaged"]))


MTP_PROMPTS = [("essay", "Write a detailed, long essay about the history of the printing press and its effects on Europe.", 256),
               ("compiler", "Explain step by step how a compiler turns source code into machine code, with examples.", 256),
               ("code", "def quicksort(arr):\n    \"\"\"Sort a list with quicksort and explain each line.\"\"\"\n", 256)]


def mtp_phase(W, bins, arms, models, OUT, spill, rounds):
    """MTP n3 and plain decode through llama-server, rotated rounds; one server per (arm, cfg, round)."""
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()
    p16 = wiki[:62000] + "\n\nSummary of the text above, in three sentences:"
    for m in [x for x in models if x in ("q4", "q4n", "q4x")]:
        for rd in range(rounds):
            order = arms[rd % len(arms):] + arms[:rd % len(arms)]
            if rd % 2:
                order = order[::-1]
            for arm in order:
                for cname, extra in (("mtp3", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]), ("plain", [])):
                    s = Server(bin_of(bins, arm, "llama-server"), model_args(W, m, spill) + ["-c", "32768"] + extra,
                               os.path.join(OUT, "mtp_%s_%s_%s_r%d.log" % (m, cname, arm, rd)), env=arm_env(arm))
                    row = {"model": m, "cfg": cname, "arm": arm, "round": rd, "loaded": s.ok}
                    if s.ok:
                        try:
                            s.complete("Hello", 8)
                            for tag, pr, n in MTP_PROMPTS + [("d16k", p16, 128)]:
                                r = s.complete(pr, n)
                                tm = r.get("timings", {})
                                row[tag] = {"tg": tm.get("predicted_per_second"), "n": tm.get("predicted_n"), "draft": tm.get("draft_n"),
                                            "acc": tm.get("draft_n_accepted"), "md5": hashlib.md5(r["content"].encode("utf-8")).hexdigest()}
                        except Exception as ex:  # noqa: BLE001
                            row["error"] = repr(ex)
                    s.stop()
                    with open(os.path.join(OUT, "mtp.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    log("mtp %s %s r%d %s: %s" % (m, cname, rd, arm, " ".join("%s=%.1f" % (t, row[t]["tg"] or 0) for t, _, _ in MTP_PROMPTS + [("d16k", "", 0)] if t in row) or row.get("error", "no load")))


CTX_L = int(os.environ.get("VK_CTX_L", "131072"))


def ctx_phase(W, bins, arms, models, OUT, spill, rounds):
    """Decode at depth 0, 32k and CTX_L through llama-server, plain and MTP3; one server per (round, arm, cfg), rotated."""
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()
    for m in [x for x in models if x in ("q4", "q4n", "q4x")]:
        L = CTX_L
        while L >= 65536:  # largest depth whose context loads with MTP3 (the bigger KV of the two configs)
            s = Server(bin_of(bins, "base", "llama-server"), model_args(W, m, spill) + ["-c", str(L + 1024), "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"],
                       os.path.join(OUT, "ctxfit_%s_%d.log" % (m, L)))
            ok = s.ok
            if ok:
                try:
                    s.complete("Hello", 4)
                except Exception:  # noqa: BLE001
                    ok = False
            s.stop()
            log("ctx fit %s L=%d ok=%s" % (m, L, ok))
            if ok:
                break
            L = L * 3 // 4 if L > 98304 else L // 2
        if L < 65536:
            log("ctx %s: no long context loads" % m); continue
        toks = None
        depths = [("d0", None), ("d32k", 32768), ("dL", L)]
        for rd in range(rounds):
            order = arms[rd % len(arms):] + arms[:rd % len(arms)]
            if rd % 2:
                order = order[::-1]
            for arm in order:
                for cname, extra in (("plain", []), ("mtp3", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"])):
                    s = Server(bin_of(bins, arm, "llama-server"), model_args(W, m, spill) + ["-c", str(L + 1024)] + extra,
                               os.path.join(OUT, "ctx_%s_%s_%s_r%d.log" % (m, cname, arm, rd)), env=arm_env(arm))
                    row = {"model": m, "cfg": cname, "arm": arm, "round": rd, "loaded": s.ok, "L": L}
                    if s.ok:
                        try:
                            if toks is None:
                                toks = http("http://127.0.0.1:%d/tokenize" % s.port, {"content": wiki})["tokens"]
                                log("wiki tokens: %d" % len(toks))
                            s.complete("Hello", 8)
                            for tag, n in depths:
                                pr = PROMPT0 if n is None else toks[:n]
                                r = http("http://127.0.0.1:%d/completion" % s.port,
                                         {"prompt": pr, "n_predict": 128, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": True})
                                tm = r.get("timings", {})
                                row[tag] = {"tg": tm.get("predicted_per_second"), "n": tm.get("predicted_n"), "pp": tm.get("prompt_per_second"),
                                            "pn": tm.get("prompt_n"), "draft": tm.get("draft_n"), "acc": tm.get("draft_n_accepted"),
                                            "md5": hashlib.md5(r["content"].encode("utf-8")).hexdigest()}
                        except Exception as ex:  # noqa: BLE001
                            row["error"] = repr(ex)
                    row["crashed"] = s.p.poll() is not None and s.ok
                    s.stop()
                    with open(os.path.join(OUT, "ctx.jsonl"), "a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
                    log("ctx %s %s r%d %s: %s" % (m, cname, rd, arm, " ".join("%s=%.2f(%s,%s)" % (t, row[t]["tg"] or 0, row[t]["md5"][:8], row[t]["pn"]) for t, _ in depths if t in row) or row.get("error", "no load")))


def summarize(OUT, arms):
    import statistics as st
    lines = []
    try:
        rows = [json.loads(l) for l in open(os.path.join(OUT, "md5.jsonl"), encoding="utf-8")]
    except OSError:
        rows = []
    for key in sorted({(r["model"], r["cfg"]) for r in rows}):
        rs = {r["arm"]: r for r in rows if (r["model"], r["cfg"]) == key}
        for tag in ("d0", "d16k", "d0b"):
            b = rs.get("base", {}).get(tag, {}).get("md5")
            lines.append("md5 %s %s %s: " % (key[0], key[1], tag) + " ".join(
                "%s=%s%s" % (a, (rs.get(a, {}).get(tag, {}).get("md5") or "NA")[:8], "" if rs.get(a, {}).get(tag, {}).get("md5") == b else "(DIFF)") for a in arms))
        lines.append("tg %s %s: " % key + " ".join("%s=%.2f/%.2f" % (a, rs.get(a, {}).get("d0", {}).get("tg") or 0, rs.get(a, {}).get("d16k", {}).get("tg") or 0) for a in arms))
    try:
        brows = [json.loads(l) for l in open(os.path.join(OUT, "bench.jsonl"), encoding="utf-8")]
    except OSError:
        brows = []
    for m in sorted({r["model"] for r in brows}):
        for t in ("pp", "pp8192", "tg"):
            med = {}
            for a in arms:
                v = [r[t] for r in brows if r["model"] == m and r["arm"] == a and r.get(t)]
                if v:
                    med[a] = (st.median(v), min(v), max(v))
            if "base" in med:
                b0 = med["base"][0]
                lines.append("bench %s %s: " % (m, t) + " ".join("%s=%.2f[%.2f-%.2f](%+.1f%%)" % (a, *med[a], 100 * (med[a][0] / b0 - 1)) for a in arms if a in med))
    try:
        mrows = [json.loads(l) for l in open(os.path.join(OUT, "mtp.jsonl"), encoding="utf-8")]
    except OSError:
        mrows = []
    for key in sorted({(r["model"], r["cfg"]) for r in mrows}):
        for t in [p[0] for p in MTP_PROMPTS] + ["d16k"]:
            med = {}
            for a in arms:
                v = [r[t]["tg"] for r in mrows if (r["model"], r["cfg"]) == key and r["arm"] == a and r.get(t, {}).get("tg")]
                if v:
                    med[a] = (st.median(v), min(v), max(v))
            if "base" in med:
                b0 = med["base"][0]
                md5s = {a: sorted({r[t]["md5"][:8] for r in mrows if (r["model"], r["cfg"]) == key and r["arm"] == a and r.get(t)}) for a in med}
                acc = {a: sorted({"%s/%s" % (r[t]["acc"], r[t]["draft"]) for r in mrows if (r["model"], r["cfg"]) == key and r["arm"] == a and r.get(t)}) for a in med}
                lines.append("mtp %s %s %s: " % (key[0], key[1], t) + " ".join("%s=%.2f[%.2f-%.2f](%+.1f%%)" % (a, *med[a], 100 * (med[a][0] / b0 - 1)) for a in arms if a in med)
                             + " | md5 " + " ".join("%s=%s" % (a, ",".join(md5s[a])) for a in md5s) + " | acc " + " ".join("%s=%s" % (a, ",".join(acc[a])) for a in acc))
    try:
        crows = [json.loads(l) for l in open(os.path.join(OUT, "ctx.jsonl"), encoding="utf-8")]
    except OSError:
        crows = []
    for key in sorted({(r["model"], r["cfg"]) for r in crows}):
        for t in ("d0", "d32k", "dL"):
            med = {}
            for a in arms:
                v = [r[t]["tg"] for r in crows if (r["model"], r["cfg"]) == key and r["arm"] == a and r.get(t, {}).get("tg")]
                if v:
                    med[a] = (st.median(v), min(v), max(v), len(v))
            if "base" in med:
                b0 = med["base"][0]
                md5s = {a: sorted({r[t]["md5"][:8] for r in crows if (r["model"], r["cfg"]) == key and r["arm"] == a and r.get(t)}) for a in med}
                pn = sorted({r[t]["pn"] for r in crows if (r["model"], r["cfg"]) == key and r.get(t)})
                lines.append("ctx %s %s %s: " % (key[0], key[1], t) + " ".join("%s=%.2f[%.2f-%.2f]n%d(%+.2f%%)" % (a, *med[a], 100 * (med[a][0] / b0 - 1)) for a in arms if a in med)
                             + " | md5 " + " ".join("%s=%s" % (a, ",".join(md5s[a])) for a in md5s) + " | prompt_n %s" % pn)
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def runp(ns):
    W = ns.work; OUT = os.path.join(W, "out" + ("_" + ns.tag if ns.tag else ""))
    os.makedirs(OUT, exist_ok=True)
    bins = json.load(open(os.path.join(W, "bins.json"), encoding="utf-8"))
    arms = [a for a in ns.arms.split(",") if arm_bin(a) in bins]
    models = [m for m in ns.models.split(",") if m]
    phases = ns.phases.split(",")
    r = subprocess.run([bin_of(bins, "base", "llama-server"), "--list-devices"], capture_output=True, text=True, timeout=120)
    devs = [l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip().startswith("Vulkan")]
    log("devices: %s" % devs)
    if not devs:
        log("FATAL no Vulkan device (would silently run on the CPU)"); sys.exit(2)
    # verify model files (prep downloaded them)
    ok_models = []
    for m in models:
        if all(os.path.exists(os.path.join(W, "models", fn.replace("/", os.sep))) and os.path.getsize(os.path.join(W, "models", fn.replace("/", os.sep))) == sz for fn, sz in MODELS[m][2]):
            ok_models.append(m)
        else:
            log("model %s missing or short" % m)
    if "ops" in phases:
        ops_phase(bins, arms, OUT)
    spill = {}
    for m in ok_models:
        fit_model(W, bins, m, OUT, spill)
    json.dump(spill, open(os.path.join(OUT, "spill.json"), "w"))
    fitted = [m for m in ok_models if m in spill]
    rows = []
    if "md5" in phases:
        md5_phase(W, bins, [a for a in arms if a != "b2"], fitted, OUT, spill, rows)
    if "kld" in phases:
        kld_phase(W, bins, [a for a in arms if a in ns.kld_arms.split(",")], [m for m in fitted if m in ns.kld_models.split(",")], OUT, spill)
    if "bench" in phases:
        bench_phase(W, bins, arms, fitted, OUT, spill, ns.rounds)
    if "mtp" in phases:
        mtp_phase(W, bins, arms, fitted, OUT, spill, ns.rounds)
    if "ctx" in phases:
        ctx_phase(W, bins, arms, fitted, OUT, spill, ns.rounds)
    summarize(OUT, arms)
    open(os.path.join(OUT, "run.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "summ"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--arms", default="base,k,g,kg")
    ap.add_argument("--models", default=",".join(ORDER))
    ap.add_argument("--kld-models", default="q4,q4x,q36,q38")
    ap.add_argument("--phases", default="ops,md5,kld,bench")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--kld-arms", default="k,kg,m")
    ns = ap.parse_args()
    if ns.cmd == "prep":
        prep(ns)
    elif ns.cmd == "summ":
        summarize(os.path.join(ns.work, "out" + ("_" + ns.tag if ns.tag else "")), ns.arms.split(","))
    else:
        runp(ns)


if __name__ == "__main__":
    main()
