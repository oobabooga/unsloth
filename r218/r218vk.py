#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r218vk.py: QUEUE_VERIFY row 218 (a2 r44 44-vk-ink-rows, LLAMA_VK_INKLING_SHARE_ROWS=1) on gfx1151 Vulkan.
Source = public unslothai/llama.cpp release source b13171-mix-036ab38 (sha256 checked); stock build S, then + 44-vk-ink-rows-v2.patch
(sha checked) as P. Arms differ in binary and env only. Public models at a pinned revision, sha256 = LFS oid. No token is sent."""
import argparse, hashlib, json, os, platform, re, shutil, statistics as stt, subprocess, sys, tarfile, threading, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
for k in [k for k in os.environ if k.startswith(("GGML_VK_", "GGML_HIP_", "GGML_CUDA_", "LLAMA_ARG_", "LLAMA_MTP_"))]:
    os.environ.pop(k)
WIN = platform.system() == "Windows"
EXE = ".exe" if WIN else ""
SDKVER = "1.4.363.1"
TAG = "b13171-mix-036ab38"
SRC_URL = "https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG)
SRC_SHA = "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2"
DIFF, DIFF_SHA = "44-vk-ink-rows-v2.patch", "fc6cef811fa2f6909babfb4dac7106c8a2fba48d818e7bce5181cd7c58bf4082"
TARGETS = ["llama-server"]
HF = "https://huggingface.co/%s/resolve/%s/%s"
MODELS = [("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
           "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736),
          ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "dspark-Inkling-2-Mini-Q8_0.gguf",
           "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0", 503889952),
          ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "mmproj-F16.gguf",
           "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f", 639348160)]
PORT = int(os.environ.get("R218_PORT", "18718"))
T0 = time.time()
LOGL = []
OUT = None


def log(*a):
    s = "%s [%5.0fs] %s" % (time.strftime("%H:%M:%S"), time.time() - T0, " ".join(str(x) for x in a))
    print(s, flush=True)
    LOGL.append(s)


def fetch(url, dest, sha=None, size=None):
    """sha256-checked download; AMD_CI_CACHE_ROOT (per-machine cache from the preamble) as in the r149 kit."""
    if os.path.exists(dest + ".ok"):
        return True, "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    croot = os.environ.get("AMD_CI_CACHE_ROOT")
    cf_ = os.path.join(croot, "f3models", sha[:16] + "_" + os.path.basename(dest)) if (croot and sha) else None
    if cf_ and os.path.exists(cf_ + ".ok"):
        try:
            try:
                os.link(cf_, dest)
            except OSError:
                shutil.copyfile(cf_, dest)
            open(dest + ".ok", "w").close()
            return True, "CACHE_HIT %s %s" % (os.path.basename(dest), sha[:12])
        except Exception as e:  # noqa: BLE001
            log("cache read failed", cf_, e)
    last = ""
    for attempt in range(6):
        try:
            h = hashlib.sha256(); n = 0; t = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "bench-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if sha and h.hexdigest() != sha:
                last = "SHA_BAD got %s want %s" % (h.hexdigest(), sha); continue
            if size and n != size:
                last = "SIZE_BAD %d want %d" % (n, size); continue
            open(dest + ".ok", "w").close()
            msg = "SHA_OK %s %s %.2f GB %.0f s" % (os.path.basename(dest), (sha or h.hexdigest())[:12], n / 1e9, time.time() - t)
            if cf_ and n > 1e9:
                try:
                    os.makedirs(os.path.dirname(cf_), exist_ok=True)
                    if shutil.disk_usage(os.path.dirname(cf_)).free > n + 80 * 2 ** 30:
                        try:
                            os.link(dest, cf_)
                        except OSError:
                            shutil.copyfile(dest, cf_)
                        open(cf_ + ".ok", "w").close(); msg += " cached"
                except Exception as e:  # noqa: BLE001
                    msg += " cache_write_failed %s" % e
            return True, msg
        except Exception as e:  # noqa: BLE001
            last = "%s: %s" % (type(e).__name__, e)
        time.sleep(min(60, 10 * (attempt + 1)))
    return False, "FAILED %s %s" % (url, last)


def run(cmd, logf, env=None, timeout=None, cwd=None):
    with open(logf, "a", encoding="utf-8", errors="replace") as f:
        f.write("$ %s\n" % " ".join(cmd)); f.flush()
        try:
            return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout, cwd=cwd)
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n"); return 124
        except OSError as e:
            f.write("OSERROR %s\n" % e); return 127


# ------------------------------------------------------------------ build
def vk_env(W):
    env = dict(os.environ)
    V = os.path.join(W, "vksdk")
    if WIN:
        if not os.path.exists(os.path.join(V, "Bin", "glslc.exe")):
            inst = os.path.join(W, "dl", "vksdk.exe")
            ok, msg = fetch("https://sdk.lunarg.com/sdk/download/%s/windows/vulkansdk-windows-X64-%s.exe" % (SDKVER, SDKVER), inst)
            log("sdk download", msg)
            rc = run([inst, "--root", V, "--accept-licenses", "--default-answer", "--confirm-command", "install"],
                     os.path.join(OUT, "sdk_install.log"), timeout=1200)
            log("sdk install rc=%d" % rc)
        if not os.path.exists(os.path.join(V, "Bin", "glslc.exe")):
            log("FATAL no glslc in", V); return None
        pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        vc = os.path.join(pf86, "Microsoft Visual Studio", "2022", "BuildTools", "VC", "Auxiliary", "Build", "vcvars64.bat")
        vsw = os.path.join(pf86, "Microsoft Visual Studio", "Installer", "vswhere.exe")
        if os.path.exists(vsw):
            p = subprocess.run([vsw, "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
            if p and os.path.exists(os.path.join(p, "VC", "Auxiliary", "Build", "vcvars64.bat")):
                vc = os.path.join(p, "VC", "Auxiliary", "Build", "vcvars64.bat")
        log("vcvars", vc)
        out = subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True, shell=True).stdout
        for ln in out.splitlines():
            if "=" in ln:
                k, v = ln.split("=", 1); env[k] = v
        env["VULKAN_SDK"] = V
        env["PATH"] = os.path.join(V, "Bin") + ";" + env.get("PATH", "")
        return env, ["-DCMAKE_PREFIX_PATH=" + V, "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl"]
    X = os.path.join(V, "x86_64")
    if not os.path.exists(os.path.join(X, "bin", "glslc")):
        os.makedirs(V, exist_ok=True)
        arc = os.path.join(W, "dl", "vksdk.tar.xz")
        ok, msg = fetch("https://sdk.lunarg.com/sdk/download/%s/linux/vulkansdk-linux-x86_64-%s.tar.xz" % (SDKVER, SDKVER), arc)
        log("sdk download", msg)
        subprocess.call(["tar", "xJf", arc, "-C", V, "--strip-components=1"])
        if os.path.exists(arc):
            os.remove(arc)
    if not os.path.exists(os.path.join(X, "bin", "glslc")):
        log("FATAL no glslc"); return None
    env["VULKAN_SDK"] = X
    env["PATH"] = os.path.join(X, "bin") + ":" + env.get("PATH", "")
    lib = os.path.join(X, "lib", "VulkanLoader", "lib", "libvulkan.so")
    lib = lib if os.path.exists(lib) else os.path.join(X, "lib", "libvulkan.so")
    return env, ["-DVulkan_LIBRARY=" + lib, "-DVulkan_INCLUDE_DIR=" + os.path.join(X, "include"), "-DCMAKE_PREFIX_PATH=" + X,
                 "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]



# ------------------------------------------------------------------ source + builds (S, then S + patch in the same build dir)
ENV_ON = "LLAMA_VK_INKLING_SHARE_ROWS"


def prepare_source(W, st):
    ok, msg = fetch(SRC_URL, os.path.join(W, "dl", os.path.basename(SRC_URL)), SRC_SHA)
    log("source", msg)
    if not ok:
        st["void"].append("source: " + msg); return None
    S = os.path.join(W, "src")
    shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(os.path.join(W, "dl", os.path.basename(SRC_URL))) as tf:
        tf.extractall(S)
    S = os.path.join(S, os.listdir(S)[0])
    for c in (["init", "-q"], ["config", "core.autocrlf", "false"]):
        subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return S


def build(W, S, st, name):
    r = vk_env(W)
    if r is None:
        st["void"].append("vk toolchain"); return None
    env, extra = r
    Bd = os.path.join(W, "build_vk")
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DGGML_OPENMP=OFF", "-DGGML_VULKAN=ON"] + extra
    t = time.time()
    if not os.path.exists(os.path.join(Bd, "build.ninja")):
        if run(["cmake", "-S", S, "-B", Bd] + flags, os.path.join(OUT, "cmake_vk.log"), env=env):
            st["void"].append("cmake vk failed"); return None
    if run(["cmake", "--build", Bd, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_%s.log" % name), env=env):
        st["void"].append("build %s failed" % name); return None
    d = os.path.join(W, "bins", name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(os.path.join(Bd, "bin"), d)
    if not WIN:
        for root, _, files in os.walk(Bd):
            for f in files:
                if ".so" in f and not os.path.exists(os.path.join(d, f)):
                    shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st["build_%s_s" % name] = round(time.time() - t)
    log("built %s in %d s -> %s" % (name, st["build_%s_s" % name], d))
    return d


def http(url, body=None, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def complete(prompt, n, **kw):
    body = {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "seed": 1234, "cache_prompt": False}
    body.update(kw)
    t = time.time(); r = http("http://127.0.0.1:%d/completion" % PORT, body); r["_wall"] = time.time() - t
    return r


TOK = None


def tokens():
    global TOK
    if TOK is None:
        text = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()[:400000]
        TOK = http("http://127.0.0.1:%d/tokenize" % PORT, {"content": text})["tokens"]
        log("tokenized", len(TOK))
    return TOK


KEEP = re.compile(r"compute buffer size|KV buffer size|RS buffer size|model buffer size|memory_breakdown_print: \|  |offloaded \d+/\d+ layers|"
                  r"ErrorOutOfDeviceMemory|failed to allocate|Device memory allocation|out of memory|failed to create context|"
                  r"LLAMA_VK_INKLING_SHARE_ROWS|exceeds|n_ubatch +=|n_ctx +=")


def arm(name, d, on, ub, mdir, threads, deep=False, conc=False, timing=True):
    rec = {"arm": name, "on": on, "ub": ub}
    lf = os.path.join(OUT, "srv", "srv_%s.log" % name); os.makedirs(os.path.dirname(lf), exist_ok=True)
    tail = ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "1048576", "--ubatch-size", str(ub), "--cache-ram", "40547",
            "-ngl", "-1", "--fit", "off", "--kv-unified", "--jinja", "--model-draft", os.path.join(mdir, "dspark-Inkling-2-Mini-Q8_0.gguf"),
            "--spec-type", "draft-dspark", "--spec-draft-n-max", "2", "--spec-draft-n-ubatch", "64", "--no-spec-draft-backend-sampling",
            "--mmproj", os.path.join(mdir, "mmproj-F16.gguf"), "--ctx-checkpoints", "9", "--device", "Vulkan0", "--verbosity", "4"]
    cmd = [os.path.join(d, "llama-server" + EXE), "-m", os.path.join(mdir, "Inkling-2-Mini-UD-Q4_K_XL.gguf")] + tail + \
          ["--threads", str(threads), "--host", "127.0.0.1", "--port", str(PORT)]
    e = dict(os.environ)
    if WIN:
        e["PATH"] = d + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = d + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    if on:
        e[ENV_ON] = "1"
    f = open(lf, "w", encoding="utf-8", errors="replace"); f.write("$ %s=%s %s\n" % (ENV_ON, e.get(ENV_ON, "<unset>"), " ".join(cmd))); f.flush()
    t0 = time.time(); p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=e)
    ok = False
    while time.time() - t0 < 1500 and p.poll() is None:
        try:
            if http("http://127.0.0.1:%d/health" % PORT, timeout=5).get("status") == "ok":
                ok = True; break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(2)
    rec["loaded"] = ok; rec["load_s"] = round(time.time() - t0, 1)
    if ok:
        try:
            T = tokens()
            r = complete("The capital of France is", 32, n_probs=10)
            rec["gshort"] = {"content": r["content"], "tokens": r.get("tokens"), "probs": r.get("completion_probabilities")}
            r = complete(T[:8192], 64, n_probs=10)
            rec["g8k"] = {"content": r["content"], "tokens": r.get("tokens"), "probs": r.get("completion_probabilities"),
                          "prompt_n": r["timings"]["prompt_n"], "pp_tps": r["timings"]["prompt_per_second"]}
            if timing:
                r = complete(T[20000:20000 + 8192], 1); rec["pp8k"] = r["timings"]["prompt_per_second"]
                r = complete("Write a long story about a lighthouse keeper.", 128, ignore_eos=True); rec["d0"] = r["timings"]["predicted_per_second"]
            if deep:
                r = complete(T[50000:50000 + 32768], 32, n_probs=5)
                rec["deep"] = {"n": r["timings"]["prompt_n"], "content": r["content"], "tokens": r.get("tokens"),
                               "pp_tps": r["timings"]["prompt_per_second"]}
            if conc:
                outs = [None] * 4

                def one(i):
                    try:
                        outs[i] = complete(T[60000 + i * 3000: 60000 + i * 3000 + 2048 + 300 * i], 48)["content"]
                    except Exception as ex:  # noqa: BLE001
                        outs[i] = "ERR %s" % ex
                th = [threading.Thread(target=one, args=(i,)) for i in range(4)]
                [x.start() for x in th]; [x.join() for x in th]
                rec["conc"] = outs
        except Exception as ex:  # noqa: BLE001
            rec["req_error"] = "%s: %s" % (type(ex).__name__, ex)
    try:
        p.terminate(); p.wait(90)
    except Exception:  # noqa: BLE001
        p.kill(); p.wait()
    f.close()
    txt = open(lf, encoding="utf-8", errors="replace").read()
    rec["rc"] = p.returncode
    rec["mem"] = [ln[:300] for ln in txt.splitlines() if KEEP.search(ln)][:200]
    rec["engaged_lines"] = len(re.findall(r"LLAMA_VK_INKLING_SHARE_ROWS engaged", txt))
    rec["engaged_tail"] = re.findall(r"LLAMA_VK_INKLING_SHARE_ROWS engaged: [^\r\n]*", txt)[-3:]
    open(os.path.join(OUT, "rows.jsonl"), "a", encoding="utf-8").write(json.dumps(rec) + "\n")
    log("ARM", name, "LOADED" if ok else "FAILED", "load_s", rec["load_s"], "pp8k", rec.get("pp8k"), "d0", rec.get("d0"),
        "eng", rec["engaged_lines"], rec.get("req_error", ""))
    time.sleep(5)
    return rec


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", choices=("linux", "windows"), required=True)
    ap.add_argument("--threads", type=int, default=16)
    a = ap.parse_args()
    W = os.path.abspath(a.work); OUT = os.path.join(W, "out")
    for sub in ("out", "dl", "m", "bins"):
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    st = {"tag": TAG, "os": a.os, "void": [], "models": ["%s@%s/%s" % (m[0], m[1], m[2]) for m in MODELS], "diff_sha": DIFF_SHA}

    def done(rc):
        st["elapsed_s"] = round(time.time() - T0)
        json.dump(st, open(os.path.join(OUT, "r218_status.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(OUT, "r218_log.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
        return rc

    mdir = os.path.join(W, "m", "ink"); ready = {}

    def dl():
        res = [fetch(HF % (repo, rev, f), os.path.join(mdir, f), sha, size) for repo, rev, f, sha, size in MODELS]
        log("models", [m for _, m in res]); st["models_dl"] = [m for _, m in res]
        ready["ink"] = all(ok for ok, _ in res)
    th = threading.Thread(target=dl); th.start()
    raw = open(os.path.join(HERE, DIFF), "rb").read().replace(b"\r\n", b"\n")  # Windows checkout: CRLF
    df = os.path.join(OUT, "patch_lf.patch"); open(df, "wb").write(raw)
    if hashlib.sha256(raw).hexdigest() != DIFF_SHA:
        st["void"].append("patch sha mismatch"); th.join(); return done(3)
    S = prepare_source(W, st)
    if not S:
        th.join(); return done(3)
    dS = build(W, S, st, "stock")
    if not dS:
        th.join(); return done(3)
    if run(["git", "-C", S, "apply", "--whitespace=nowarn", df], os.path.join(OUT, "patch.log")):
        st["void"].append("patch does not apply"); th.join(); return done(3)
    dP = build(W, S, st, "patch")
    if not dP:
        th.join(); return done(3)
    th.join()
    if not ready.get("ink"):
        st["void"].append("model download"); return done(3)
    st["arms"] = []
    # the Studio-pre-#24654 argv that failed (52018217072 B): stock, patched off, patched on
    st["arms"].append(arm("S_u1024", dS, False, 1024, mdir, a.threads, timing=False))
    st["arms"].append(arm("Poff_u1024", dP, False, 1024, mdir, a.threads, timing=False))
    st["arms"].append(arm("Pon_u1024", dP, True, 1024, mdir, a.threads, deep=True, conc=True))
    # Studio main's Auto width (512): matched-width identity and memory, off vs on
    st["arms"].append(arm("Poff_u512", dP, False, 512, mdir, a.threads, deep=True))
    st["arms"].append(arm("Pon_u512", dP, True, 512, mdir, a.threads, deep=True))
    return done(0)


if __name__ == "__main__":
    sys.exit(main())
