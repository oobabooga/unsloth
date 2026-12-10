#!/usr/bin/env python3
"""Decode pins round 8 (P5 QSA all-fit bypass in libllama + HIP-compiled CUDA changes) on gfx1151.
Was: Vulkan pin candidates on gfx1151 (Linux RADV and Windows AMD driver): base = our merged pin tree (b13121 + pins +
reconcile_op_count), arms = base + upstream Vulkan patches. Cross-platform (Linux bash runner / Windows PowerShell runner).

  vk.py prep --work W            Vulkan SDK, source, incremental builds of every arm, model downloads (threads)
  vk.py run  --work W --phases ops,md5,kld,bench

Arms: base, k (+34261 small-K K-quant mat-vec), g (+34011 command buffer reuse), kg (both). b2 = base binary again (A/A).
Outputs under W/out: build_*.log, ops_<arm>_<op>.txt, md5.jsonl, kld.jsonl, bench.jsonl, summary.txt.
"""
import argparse, concurrent.futures as cf, hashlib, json, os, platform, shutil, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = platform.system() == "Windows"
EXE = ".exe" if WIN else ""
SDKVER = "1.4.363.1"
ARMS = {"base": [], "h": ["head.patch"]}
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
        return env, []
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
    return env, ["-DVulkan_LIBRARY=" + os.path.join(X, "lib", "VulkanLoader", "lib", "libvulkan.so"), "-DVulkan_INCLUDE_DIR=" + os.path.join(X, "include")]


TREES = {"base": "3484a175f1085748830de7640bb51d726bae6775432f10537596cdf71660d6de", "h": "d58478e1cede544fe43902944280f04fc434952537f38ed7e3f5ebe398ec6baa"}  # sha256 of sorted "blob path" (trees 420d50ba / b6c01ab7)
TARGETS = ["llama-server", "llama-bench", "llama-completion", "test-backend-ops"]


def prep(ns):
    W = ns.work; OUT = os.path.join(W, "out")
    for d in (OUT, os.path.join(W, "models"), os.path.join(W, "bins")):
        os.makedirs(d, exist_ok=True)
    names = [m for m in ns.models.split(",") if m]
    futs = download_models(W, names)
    if not [a for a in ns.arms.split(",") if a]:
        bins = prep_rocm(W, OUT, ns.rocm_url, ns.rocm_sha) if ns.rocm_url else {}
        json.dump(bins, open(os.path.join(W, "bins.json"), "w", encoding="utf-8"), indent=1)
        for f in futs:
            ok, msg = f.result(); log(msg)
        open(os.path.join(OUT, "prep.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
        sys.exit(0 if bins else 1)
    r = vk_env(W, OUT)
    if r is None:
        sys.exit(1)
    env, extra = r
    S = os.path.join(W, "src"); B = os.path.join(W, "build")
    os.makedirs(S, exist_ok=True)
    import tarfile
    with tarfile.open(os.path.join(HERE, "src", "base.tar.xz")) as tf:
        tf.extractall(S)
    for c in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A", "-f"],
              ["-c", "user.name=ci", "-c", "user.email=ci@localhost", "commit", "-qm", "base"]):
        subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF",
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
        subprocess.call(["git", "-C", S, "add", "-A", "-f"])
        # content hash of the tree without file modes (Windows git keeps no executable bit): sha256 of sorted "blob path" lines
        ls = subprocess.run(["git", "-C", S, "ls-files", "-s"], capture_output=True, text=True).stdout.splitlines()
        tree = hashlib.sha256("".join(sorted(l.split()[1] + " " + l.split("\t", 1)[1] + "\n" for l in ls)).encode()).hexdigest()
        subprocess.call(["git", "-C", S, "reset", "-q"])
        log("tree %s %s (want %s)" % (arm, tree, TREES.get(arm)))
        if tree != TREES.get(arm):
            log("FATAL tree mismatch for %s" % arm); continue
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
    if ns.rocm_url:
        bins.update(prep_rocm(W, OUT, ns.rocm_url, ns.rocm_sha))
    json.dump(bins, open(os.path.join(W, "bins.json"), "w", encoding="utf-8"), indent=1)
    if "base" in bins:
        r = subprocess.run([os.path.join(bins["base"], "llama-server" + EXE), "--list-devices"], capture_output=True, text=True, timeout=120)
        log("devices: " + " | ".join(l.strip() for l in (r.stdout + r.stderr).splitlines() if "Vulkan" in l)[:500])
    oks = []
    for f in futs:
        ok, msg = f.result(); log(msg); oks.append(ok)
    open(os.path.join(OUT, "prep.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
    sys.exit(0 if bins else 1)


def prep_rocm(W, OUT, url, want):
    """Release ROCm gfx1151 bundle (= BASE source built by CI) with libggml-hip + libllama swapped for local TheRock builds of
    BASE (rbase) and HEAD (rh), same flags for both."""
    import hashlib, lzma, tarfile
    arc = os.path.join(W, "rocm_rel.tar.gz")
    ok, msg = fetch(url, arc)
    log("rocm bundle " + msg)
    h = hashlib.sha256(open(arc, "rb").read()).hexdigest()
    if h != want:
        log("FATAL rocm bundle sha %s != %s" % (h, want)); return {}
    rel = os.path.join(W, "bins", "rel")
    os.makedirs(rel, exist_ok=True)
    with tarfile.open(arc) as tf:
        tf.extractall(rel)
    man = json.load(open(os.path.join(HERE, "libs", "libs.json"), encoding="utf-8"))
    out = {}
    for arm, sub in (("rbase", "base"), ("rh", "head")):
        d = os.path.join(W, "bins", arm)
        shutil.copytree(rel, d, symlinks=True)
        good = True
        for name, dig in man[sub].items():
            t = os.path.join(d, name)
            if not os.path.isfile(t) or os.path.islink(t):
                log("FATAL %s: no regular %s in the bundle" % (arm, name)); good = False; break
            with lzma.open(os.path.join(HERE, "libs", sub, name + ".xz")) as fi:
                data = fi.read()
            if hashlib.sha256(data).hexdigest() != dig:
                log("FATAL %s: sha of %s" % (arm, name)); good = False; break
            os.remove(t)
            open(t, "wb").write(data); os.chmod(t, 0o755)
            log("swap %s %s %s" % (arm, name, dig[:12]))
        if good:
            out[arm] = d
    os.remove(arc)
    return out


def eng_phase(W, bins, arms, models, OUT, spill):
    """P5 engagement: GGML_SCHED_DEBUG=2 node listing of a 4-token llama-completion; count indexer / all-fit mask nodes."""
    for m in models:
        for arm in arms:
            if arm in ("b2", "rb2"):
                continue
            e = arm_env(arm); e["GGML_SCHED_DEBUG"] = "2"
            lf = os.path.join(W, "eng_tmp.txt")
            cmd = [bin_of(bins, arm, "llama-completion")] + model_args(W, m, spill) + ["-c", "4096", "-n", "4", "--temp", "0", "--seed", "1",
                   "-no-cnv", "--no-display-prompt", "--verbosity", "5", "-p", PROMPT0]
            with open(lf, "wb") as f:
                try:
                    rc = subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=os.path.dirname(cmd[0]), env=e, timeout=900)
                except subprocess.TimeoutExpired:
                    rc = 124
            cnt = {"indexer_k": 0, "indexer": 0, "qsa_allfit": 0, "split": 0, "lines": 0}
            sample = []
            with open(lf, "rb") as f:
                for l in f:
                    cnt["lines"] += 1
                    if b"## SPLIT" in l:
                        cnt["split"] += 1
                    for k in ("indexer_k", "qsa_allfit"):
                        if k.encode() in l:
                            cnt[k] += 1
                    if b"qsa_allfit" in l and len(sample) < 40:
                        sample.append(l.decode("utf-8", "replace").rstrip()[:240])
                    if b"indexer" in l:
                        cnt["indexer"] += 1
                        if len(sample) < 20:
                            sample.append(l.decode("utf-8", "replace").rstrip()[:200])
                    if b"model buffer size" in l or b"using device" in l:
                        sample.append(l.decode("utf-8", "replace").rstrip()[:200])
            os.remove(lf)
            row = {"model": m, "arm": arm, "rc": rc, **cnt, "sample": sample}
            with open(os.path.join(OUT, "eng.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            log("eng %s %s rc=%d %s" % (m, arm, rc, {k: v for k, v in cnt.items()}))


# ---------------------------------------------------------------- run
KS = {"GGML_CUDA_HC_MIX_UP_TYPES": "0", "GGML_CUDA_ROUTER_TOPK_FUSION": "0", "GGML_CUDA_MOE_TAIL_FUSION": "0",
      "LLAMA_QSA_ALLFIT_BYPASS": "0", "GGML_CUDA_FA_VEC_GQA_SHARE": "0"}
ARM_ENV = {"hk": ("h", KS), "rhk": ("rh", KS), "b2": ("base", {}), "rb2": ("rbase", {})}


def arm_bin(arm):
    return ARM_ENV[arm][0] if arm in ARM_ENV else arm


def arm_env(arm):
    e = dict(os.environ)
    e.update(ARM_ENV.get(arm, ("", {}))[1])
    if arm_bin(arm).startswith("r") and not WIN:  # release ROCm bundle: its own ROCm runtime next to the binaries
        e["LD_LIBRARY_PATH"] = BINS[arm_bin(arm)] + ":" + e.get("LD_LIBRARY_PATH", "")
    return e


BINS = {}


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
    fa = "base" if "base" in bins else "rbase"
    for n in (0, 16, 32, 48):
        spill[m] = n
        s = Server(bin_of(bins, fa, "llama-server"), model_args(W, m, spill) + ["-c", "20480"], os.path.join(OUT, "fit_%s_%d.log" % (m, n)), env=arm_env(fa))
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
        if m == "q4":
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
                                        "head": r["content"][:80]}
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
           "m0": "MUL_MAT_FUSION,MOE_DOWN_SUM"}
    if os.environ.get("VK_OPS_BASE"):
        ops["base"] = os.environ["VK_OPS_BASE"]
    for arm in arms:
        if arm == "b2":
            continue
        f = os.path.join(OUT, "ops_%s.txt" % arm)
        t = time.time()
        rc = run([bin_of(bins, arm, "test-backend-ops"), "test", "-b", "Vulkan0", "-o", ops.get(arm, "MUL_MAT")], f, timeout=5400, env=arm_env(arm))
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
                args = [bin_of(bins, arm, "llama-bench"), "-m", model_path(W, m), "-ngl", "999", "-fa", "1", "-p", "0", "-n", "128", "-r", "3", "-o", "jsonl"]
                if spill.get(m):
                    args += ["-ncmoe", str(spill[m])]
                r = subprocess.run(args, capture_output=True, text=True, cwd=os.path.dirname(args[0]), timeout=1800, env=arm_env(arm))
                res = {}
                for l in r.stdout.splitlines():
                    try:
                        j = json.loads(l)
                    except ValueError:
                        continue
                    res["pp" if j.get("n_gen", 0) == 0 else "tg"] = j.get("avg_ts")
                row = {"model": m, "round": rd, "arm": arm, "rc": r.returncode, **res}
                if r.returncode:
                    row["err"] = (r.stderr or "")[-400:]
                with open(os.path.join(OUT, "bench.jsonl"), "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                log("bench %s r%d %s rc=%d pp=%s tg=%s" % (m, rd, arm, r.returncode, res.get("pp"), res.get("tg")))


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
            ref = lambda a: rs.get("rbase" if a.startswith("r") else "base", {}).get(tag, {}).get("md5")
            lines.append("md5 %s %s %s: " % (key[0], key[1], tag) + " ".join(
                "%s=%s%s" % (a, (rs.get(a, {}).get(tag, {}).get("md5") or "NA")[:8], "" if rs.get(a, {}).get(tag, {}).get("md5") == ref(a) else "(DIFF)") for a in arms))
        lines.append("tg %s %s: " % key + " ".join("%s=%.2f/%.2f" % (a, rs.get(a, {}).get("d0", {}).get("tg") or 0, rs.get(a, {}).get("d16k", {}).get("tg") or 0) for a in arms))
    try:
        brows = [json.loads(l) for l in open(os.path.join(OUT, "bench.jsonl"), encoding="utf-8")]
    except OSError:
        brows = []
    for m in sorted({r["model"] for r in brows}):
        for t in ("tg", "pp"):
            med = {}
            for a in arms:
                v = [r[t] for r in brows if r["model"] == m and r["arm"] == a and r.get(t)]
                if v:
                    med[a] = (st.median(v), min(v), max(v))
            for refa in ("base", "rbase"):
                if refa in med:
                    b0 = med[refa][0]
                    grp = [a for a in arms if a in med and (a.startswith("r") == refa.startswith("r"))]
                    lines.append("bench %s %s vs %s: " % (m, t, refa) + " ".join("%s=%.2f[%.2f-%.2f](%+.1f%%)" % (a, *med[a], 100 * (med[a][0] / b0 - 1)) for a in grp))
    open(os.path.join(OUT, "summary.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def runp(ns):
    W = ns.work; OUT = os.path.join(W, "out" + ("_" + ns.tag if ns.tag else ""))
    os.makedirs(OUT, exist_ok=True)
    bins = json.load(open(os.path.join(W, "bins.json"), encoding="utf-8"))
    BINS.update(bins)
    if "rbase" in bins:
        r = subprocess.run([bin_of(bins, "rbase", "llama-server"), "--list-devices"], capture_output=True, text=True, timeout=120, env=arm_env("rbase"))
        rd = [l.strip() for l in (r.stdout + r.stderr).splitlines() if "ROCm" in l]
        log("rocm devices: %s" % rd)
        if not rd:
            log("FATAL no ROCm device in the release bundle arms"); sys.exit(2)
    arms = [a for a in ns.arms.split(",") if arm_bin(a) in bins]
    models = [m for m in ns.models.split(",") if m]
    phases = ns.phases.split(",")
    if "base" in bins:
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
    if "eng" in phases:
        eng_phase(W, bins, arms, fitted, OUT, spill)
    if "md5" in phases:
        md5_phase(W, bins, [a for a in arms if a not in ("b2", "rb2")], fitted, OUT, spill, rows)
    if "kld" in phases:
        kld_phase(W, bins, [a for a in arms if a in ns.kld_arms.split(",")], [m for m in fitted if m in ns.kld_models.split(",")], OUT, spill)
    if "bench" in phases:
        bench_phase(W, bins, arms, fitted, OUT, spill, ns.rounds)
    summarize(OUT, arms)
    open(os.path.join(OUT, "run.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "summ"])
    ap.add_argument("--work", required=True)
    ap.add_argument("--arms", default="base,h")
    ap.add_argument("--models", default="q4x")
    ap.add_argument("--kld-models", default="q4,q4x,q36,q38")
    ap.add_argument("--phases", default="eng,md5,bench")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--tag", default="")
    ap.add_argument("--kld-arms", default="k,kg,m")
    ap.add_argument("--rocm-url", default="")
    ap.add_argument("--rocm-sha", default="")
    ns = ap.parse_args()
    if ns.cmd == "prep":
        prep(ns)
    elif ns.cmd == "summ":
        summarize(os.path.join(ns.work, "out" + ("_" + ns.tag if ns.tag else "")), ns.arms.split(","))
    else:
        runp(ns)


if __name__ == "__main__":
    main()
