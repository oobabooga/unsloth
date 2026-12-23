#!/usr/bin/env python3
"""vks.py: row 124 v3 (o1 r131; a2 r28 28-vk-situ, GGML_VK_SITU) Studio llama-server A/A on AMD CI gfx1151 (Linux RADV / Windows).

Source = the published r15 source of unslothai/llama.cpp (source.json, sha256 checked) + situ_v4.patch (row 424: situ_v3 on r15)
(= situ_v2 + GGML_VK_SITU_MIN_T: the fused SiTU takes only graphs with >= MIN_T tokens, default 64, so decode / verify / small
draft batches keep the stock graph; engagement line "ggml_vulkan: GGML_VK_SITU=1 -> fused SiTU enabled|off on <dev> (... min_t=N)").
Unset / =0 = stock (kill switch). Built on the runner (LunarG Vulkan SDK; MSVC on Windows, gcc on Linux). Public model, anonymous HF.
v3 attribution (the v2 Windows run lost 1.9% d16k decode although no decode graph can fuse): arm ONX = GGML_VK_SITU=1 with
GGML_VK_SITU_MIN_T=100000 (pipeline built, nothing fused: static side effects only); cell d16k_cool = the same 16K prompt again
after a 20 s idle, served from the prompt cache (decode at depth 16K that does NOT follow a fresh 30 s prefill).

Phases (one process, Vulkan0 only, arms = env of the same binary):
  build    SDK + source + patch + cmake (model + drafters download in a thread meanwhile)
  capture  Studio main (git clone --depth 1) plan-only capture of its llama-server argv for Inkling-2-Mini UD-Q4_K_XL on THIS
           binary (studio_argv_real.py, ROCm torch venv so Studio enumerates the APU, spec auto, ctx Auto). Capture failure ->
           fallback argv (FLEET4 ink_stvk shape) and verdict tag ARGV=fallback.
  ops      test-backend-ops -o SITU with GGML_VK_SITU=0 then 1 (8 extended cases must run and pass in both)
  logger   Studio argv + GGML_VK_PERF_LOGGER=1, one pp8k request + one 32-token decode per arm (OFF, ON): 48 SITU SCALE per
           full ub512 MoE graph in ON, 0 in OFF, nine-op deltas (hitcheck-style); 0 SITU in every graph whose MoE batch < 64
  kld      llama-perplexity --kl-divergence vs OFF (wiki, -c 512, 24 chunks) for ON and OFF_aa
  bench    Studio argv, fresh server per launch, arms OFF / ON / OFF_aa / ONX in a Williams 4x4 order over --rounds (default 4);
           per launch: warm-up, pp8k x2 (cache_prompt false, n_predict 1), d0 decode (n_predict 256), d16k (16K prompt +
           n_predict 128), d16k_cool (20 s idle, same 16K prompt, cache_prompt true, n_predict 128), 3 greedy identity prompts
           (temp 0, top_k 1, 64 tok). Same explicit --threads on every arm; n_threads read from the log.
Gates and verdict: summarize.py (also runs at the end of this script).

  python -u vks.py --work DIR --os linux|windows [--rounds 4] [--budget-min 120] [--threads 8]
         [--bins DIR --model PATH --studio-src DIR --cap-py PY (local dry run)] [--phases capture,ops,logger,kld,bench]
Exit 0 = result written (out/vks_status.json, out/SUMMARY.md, out/VERDICT.txt); 3 = VOID before any measurement.
"""
import argparse, hashlib, json, os, platform, re, shutil, statistics as stt, subprocess, sys, tarfile, threading, time
import urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
for k in [k for k in os.environ if k.startswith(("GGML_VK_", "LLAMA_ARG_"))]:
    os.environ.pop(k)
WIN = platform.system() == "Windows"
EXE = ".exe" if WIN else ""
SDKVER = "1.4.363.1"
SOURCE = json.load(open(os.path.join(HERE, "source.json"), encoding="utf-8"))  # written by mk_ci.sh: the published r15 release and the sha256 of its source
TAG = SOURCE["tag"]
SRC_URL = "https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG)
SRC_SHA = SOURCE["sha256"]
INK = "unsloth/Inkling-2-Mini-GGUF"
INKR = "8078d149286eec7193795413b9e0643da6d11fa1"
FILES = [("Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736),
         ("dspark-Inkling-2-Mini-Q8_0.gguf", "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0", 503889952),
         ("dspark-Inkling-2-Mini-Q8_0_Old.gguf", "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773", 402278560)]
TARGETS = ["llama-server", "llama-perplexity", "test-backend-ops"]
SW = "GGML_VK_SITU"
SWT = "GGML_VK_SITU_MIN_T"
PATCH = "situ_v4.patch"
ARMS = {"OFF": {}, "ON": {SW: "1"}, "OFF_aa": {}, "ONX": {SW: "1", SWT: "100000"}, "KILL0": {SW: "0"}}
COOL_S = 20
TORCH_IDX = ["https://repo.amd.com/rocm/whl/gfx1151/", "https://repo.amd.com/rocm/whl-multi-arch/"]
CAP_DEPS = ["fastapi", "pydantic", "structlog", "huggingface_hub>=1.32", "psutil", "gguf", "json5", "jinja2", "httpx", "packaging",
            "typer", "cryptography", "pyjwt", "python-multipart", "pyyaml", "requests", "sqlalchemy", "aiofiles", "uvicorn", "orjson"]
DROP = {"-m": 1, "--model": 1, "--port": 1, "--host": 1, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1,
        "--video-ffmpeg-dir": 1, "--threads": 1, "-t": 1, "--metrics": 0}
# FLEET4 ink_stvk (Studio 12-16 on gfx1151 Linux Vulkan) minus paths; used only if the live capture fails (verdict says ARGV=fallback)
FALLBACK = ["--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "600064", "-ngl", "-1", "--fit", "off", "--jinja",
            "--model-draft", "@D:dspark-Inkling-2-Mini-Q8_0_Old.gguf", "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
            "--spec-draft-n-ubatch", "64", "--no-spec-draft-backend-sampling", "--chat-template-kwargs", '{"reasoning_effort": "high"}',
            "--device", "Vulkan0"]
PORT = int(os.environ.get("VKS_PORT", "18741"))
T0 = time.time()
LOGL = []
OUT = None


def log(*a):
    s = "%s [%5.0fs] %s" % (time.strftime("%H:%M:%S"), time.time() - T0, " ".join(str(x) for x in a))
    print(s, flush=True)
    LOGL.append(s)


def free_gb(p):
    return shutil.disk_usage(p).free / 1e9


def fetch(url, dest, sha=None, size=None):
    if os.path.exists(dest + ".ok"):
        return True, "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = ""
    for attempt in range(6):
        try:
            h = hashlib.sha256(); n = 0; t = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""):
                    o.write(b); h.update(b); n += len(b)
            if sha and h.hexdigest() != sha:
                last = "SHA_BAD got %s want %s" % (h.hexdigest(), sha); continue
            if size and n != size:
                last = "SIZE_BAD %d want %d" % (n, size); continue
            open(dest + ".ok", "w").close()
            return True, "ok %s %s %.2f GB %.0f s" % (os.path.basename(dest), (sha or h.hexdigest())[:12], n / 1e9, time.time() - t)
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


# ------------------------------------------------------------------ build (same recipe as vkb122-124, runs 50413321632 / 50413582451)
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


def build(W, st):
    ok, msg = fetch(SRC_URL, os.path.join(W, "dl", os.path.basename(SRC_URL)), SRC_SHA)
    log("source", msg)
    if not ok:
        st["void"].append("source: " + msg); return None
    r = vk_env(W)
    if r is None:
        st["void"].append("Vulkan SDK"); return None
    env, extra = r
    S = os.path.join(W, "src")
    shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(os.path.join(W, "dl", os.path.basename(SRC_URL))) as tf:
        tf.extractall(S)
    S = os.path.join(S, "llama.cpp-" + TAG)
    for c in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A"],
              ["-c", "user.name=ci", "-c", "user.email=ci@localhost", "commit", "-qm", "base"]):
        subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pf = os.path.join(HERE, PATCH)
    st["patch_sha256"] = hashlib.sha256(open(pf, "rb").read()).hexdigest()
    rc = run(["git", "-C", S, "apply", "--check", pf], os.path.join(OUT, "patch.log"))
    rc = rc or run(["git", "-C", S, "apply", pf], os.path.join(OUT, "patch.log"))
    if rc:
        st["void"].append("%s does not apply (patch.log)" % PATCH); return None
    Bd = os.path.join(W, "build")
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF",
             "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON",
             "-DGGML_OPENMP=OFF"] + extra
    t = time.time()
    if run(["cmake", "-S", S, "-B", Bd] + flags, os.path.join(OUT, "cmake.log"), env=env):
        st["void"].append("cmake configure failed (cmake.log)"); return None
    if run(["cmake", "--build", Bd, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build.log"), env=env):
        st["void"].append("build failed (build.log)"); return None
    d = os.path.join(W, "bins", "vk")
    shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    if not WIN:
        for root, _, files in os.walk(Bd):
            for f in files:
                if ".so" in f and not os.path.exists(os.path.join(d, f)):
                    shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st["build_s"] = round(time.time() - t)
    log("built in %d s -> %s" % (st["build_s"], d))
    return d


# ------------------------------------------------------------------ helpers
def tool(d, name):
    return os.path.join(d, name + EXE)


def arm_env(d, arm, extra=None):
    e = dict(os.environ)
    if not WIN:
        e["LD_LIBRARY_PATH"] = d + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    else:
        e["PATH"] = d + os.pathsep + e.get("PATH", "")
    e.update(ARMS.get(arm, {}))
    e.update(extra or {})
    return e


def http(url, body=None, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ------------------------------------------------------------------ Studio capture
def venv(W, name):
    vd = os.path.join(W, name)
    py = os.path.join(vd, "Scripts" if WIN else "bin", "python" + EXE)
    if not os.path.exists(py):
        if subprocess.run([sys.executable, "-m", "venv", vd], timeout=600).returncode or not os.path.exists(py):
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--user", "virtualenv"], timeout=900)
            subprocess.run([sys.executable, "-m", "virtualenv", "-q", vd], check=True, timeout=900)
        subprocess.run([py, "-m", "pip", "install", "-q", "--upgrade", "pip"], timeout=600)
    return py


def pip(py, args, tag, timeout=2400):
    e = {k: v for k, v in os.environ.items() if not k.startswith("PIP_")}; e["PIP_CONFIG_FILE"] = os.devnull
    r = subprocess.run([py, "-m", "pip", "install", "--disable-pip-version-check"] + args, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace", env=e)
    open(os.path.join(OUT, "pip_%s.log" % tag), "a", encoding="utf-8").write("$ %s\nrc %s\n%s\n%s\n" % (args, r.returncode, r.stdout[-6000:], r.stderr[-6000:]))
    log("pip", tag, "rc", r.returncode, r.stderr[-400:] if r.returncode else "")
    return r.returncode == 0


def capture_python(W):
    """Studio capture venv WITH ROCm torch (so Studio enumerates the APU, as FLEET4 / f3amd), then Studio's backend deps."""
    py = venv(W, "venv_cap")
    ok = False
    for idx in TORCH_IDX:
        if pip(py, ["--no-deps", "--index-url", idx, "torch"], "torch", timeout=3000):
            pip(py, ["--index-url", idx, "--extra-index-url", "https://pypi.org/simple", "torch", "numpy"], "torch", timeout=3000)
            ok = True; break
    t = subprocess.run([py, "-c", "import torch;print(torch.__version__, torch.version.hip, torch.cuda.is_available(), "
                        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"], capture_output=True, text=True, timeout=600)
    log("torch ok=%s: %s %s" % (ok, t.stdout.strip(), t.stderr[-300:]))
    pip(py, ["-q"] + CAP_DEPS, "capdeps")
    return py, t.stdout.strip()


def clean(argv):
    a = argv[1:]; out = []; i = 0
    while i < len(a):
        if a[i] in DROP:
            i += 1 + DROP[a[i]]; continue
        out.append(a[i]); i += 1
    return out


def studio_capture(W, d, mdir, st, studio_src=None, cap_py=None):
    """Returns the server argv tail (no -m/--port/--threads) Studio would launch for Inkling on this binary."""
    res = {"source": "fallback"}
    try:
        torch_line = "-"
        if not cap_py:
            cap_py, torch_line = capture_python(W)
        src = studio_src or os.path.join(W, "unsloth")
        if not studio_src and not os.path.isdir(src):
            subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
        res["studio_commit"] = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
        res["torch"] = torch_line
        j = os.path.join(OUT, "sargv", "ink_studio.json"); os.makedirs(os.path.dirname(j), exist_ok=True)
        e = arm_env(d, "OFF"); e["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                            "--fakebin", tool(d, "llama-server"), "--model", os.path.join(mdir, FILES[0][0]), "--ctx", "0", "--spec", "auto",
                            "--label", "ink_studio", "--out-json", j], capture_output=True, text=True, env=e, timeout=900,
                           encoding="utf-8", errors="replace")
        open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
        if r.returncode == 0 and os.path.exists(j):
            rj = json.load(open(j, encoding="utf-8"))
            if rj.get("argv"):
                res.update(source="studio", argv_full=rj["argv"], env_added={k: v for k, v in (rj.get("env_added") or {}).items()
                                                                            if k not in ("PATH", "LD_LIBRARY_PATH")},
                           tail=clean(rj["argv"]), backend=rj.get("backend"))
        if res["source"] != "studio":
            res["error"] = "rc=%s %s" % (r.returncode, (r.stdout + r.stderr)[-1500:])
    except Exception as ex:  # noqa: BLE001
        res["error"] = "%s: %s" % (type(ex).__name__, ex)
    if res["source"] != "studio":
        res["tail"] = [x.replace("@D:", mdir + os.sep) for x in FALLBACK]
        st["warn"].append("ARGV=fallback: Studio capture failed (%s)" % res.get("error", "?")[:300])
    st["studio"] = res
    log("studio argv (%s):" % res["source"], " ".join(res["tail"]))
    return res["tail"], res.get("env_added") or {}


# ------------------------------------------------------------------ phases
def ops_phase(d, st):
    res = {}
    for v in ("0", "1"):
        key = "SITU_%s=%s" % (SW, v)
        f = os.path.join(OUT, "ops_SITU_%s.txt" % v)
        rc = run([tool(d, "test-backend-ops"), "test", "-b", "Vulkan0", "-o", "SITU"], f, env=arm_env(d, "OFF", {SW: v}), timeout=2400)
        txt = open(f, encoding="utf-8", errors="replace").read()
        m = re.findall(r"(\d+)/(\d+) tests passed", txt)
        ink = [ln.strip() for ln in txt.splitlines() if "SITU(" in ln and "[" in ln]
        r = {"rc": rc, "passed": [list(map(int, x)) for x in m], "target_ok": sum(1 for x in ink if "OK" in x),
             "target_unsupported": sum(1 for x in ink if "not supported" in x),
             "fails": [ln.strip() for ln in txt.splitlines() if "FAIL" in ln and "[" in ln][:10]}
        r["ok"] = rc == 0 and bool(m) and all(int(a) == int(b) > 0 for a, b in m) and r["target_ok"] >= 14 and not r["target_unsupported"]
        res[key] = r
        log("ops", key, json.dumps(r)[:400])
    st["ops"] = res


class Server:
    def __init__(self, d, mpath, tail, senv, arm, tag, threads, extra_env=None):
        self.lf = os.path.join(OUT, "srv_%s.log" % tag)
        # ggml INFO lines (engagement line, compute buffer sizes) only reach the server log at verbosity >= 4 (Studio passes 4 itself)
        vb = [] if ("--verbosity" in tail or "-lv" in tail) else ["--verbosity", "4"]
        self.cmd = [tool(d, "llama-server"), "-m", mpath] + tail + vb + ["--threads", str(threads), "--host", "127.0.0.1", "--port", str(PORT)]
        e = arm_env(d, arm, dict(senv, **(extra_env or {})))
        self.f = open(self.lf, "w", encoding="utf-8", errors="replace")
        self.f.write("$ %s=%s %s=%s %s\n" % (SW, e.get(SW, "<unset>"), SWT, e.get(SWT, "<unset>"), " ".join(self.cmd))); self.f.flush()
        self.t0 = time.time()
        self.p = subprocess.Popen(self.cmd, stdout=self.f, stderr=subprocess.STDOUT, env=e)
        self.load_s = None

    def wait(self, limit=1200):
        while time.time() - self.t0 < limit and self.p.poll() is None:
            try:
                if http("http://127.0.0.1:%d/health" % PORT, timeout=5).get("status") == "ok":
                    self.load_s = round(time.time() - self.t0, 1); return True
            except Exception:  # noqa: BLE001
                pass
            time.sleep(2)
        return False

    def complete(self, prompt, n, **kw):
        body = {"prompt": prompt, "n_predict": n, "temperature": 0, "top_k": 1, "seed": 1, "cache_prompt": False}
        body.update(kw)
        return http("http://127.0.0.1:%d/completion" % PORT, body)

    def stop(self):
        try:
            self.p.terminate(); self.p.wait(60)
        except Exception:  # noqa: BLE001
            self.p.kill()
        self.f.close()


def prompts():
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()
    # ~8K / ~16K tokens of wiki text; distinct offsets per round so nothing can be reused
    return wiki, {"id1_2full_partial": wiki[:5600] + "\n\nIn one paragraph, the text above says that",
                  "id2_1full_partial": wiki[6000:9200] + "\n\nThe main point of this passage is",
                  "id3_short": "The history of the lighthouse on the northern cape begins in 1821, when"}


def tok_slice(srv, text, n_tok):
    """text prefix with ~n_tok tokens (server /tokenize), so pp8k is 8192 +- a few tokens on both drivers."""
    try:
        toks = http("http://127.0.0.1:%d/tokenize" % PORT, {"content": text[:n_tok * 8]}).get("tokens", [])
        if len(toks) >= n_tok:
            return http("http://127.0.0.1:%d/detokenize" % PORT, {"tokens": toks[:n_tok]}).get("content", text[:n_tok * 4])
    except Exception:  # noqa: BLE001
        pass
    return text[:n_tok * 4]


def logger_phase(d, mpath, tail, senv, threads, st):
    wiki, _ = prompts()
    res = {}
    for arm in ("OFF", "ON"):
        s = Server(d, mpath, tail, senv, arm, "logger_" + arm, threads, {"GGML_VK_PERF_LOGGER": "1"})
        try:
            if not s.wait():
                res[arm] = {"error": "server not healthy rc=%s" % s.p.poll()}; continue
            p8 = tok_slice(s, wiki[20000:], 8192)
            r = s.complete(p8, 1)
            res[arm] = {"prompt_n": r.get("timings", {}).get("prompt_n")}
            # decode / verify graphs (MoE batch < 64) must keep the stock chain: summarize.py checks 0 SITU there
            r = s.complete("The history of the lighthouse on the northern cape begins in 1821, when", 32)
            res[arm]["decode_n"] = r.get("timings", {}).get("predicted_n")
        except Exception as ex:  # noqa: BLE001
            res[arm] = {"error": "%s: %s" % (type(ex).__name__, ex)}
        finally:
            s.stop()
        log("logger", arm, json.dumps(res[arm]))
    st["logger"] = res


def kld_phase(W, d, model, st):
    wiki = os.path.join(HERE, "wiki.test.raw")
    base_f = os.path.join(W, "kld_base.bin")
    common = ["-m", model, "-ngl", "99", "-fa", "on", "-dev", "Vulkan0", "-f", wiki, "-c", "512", "-b", "512", "-ub", "512", "--chunks", "24"]
    rc = run([tool(d, "llama-perplexity")] + common + ["--kl-divergence-base", base_f], os.path.join(OUT, "kld_OFF_base.log"),
             env=arm_env(d, "OFF"), timeout=1800)
    if rc:
        st["kld_rc"] = {"base": rc}; return
    st["kld_rc"] = {"base": 0}
    for arm in ("ON", "OFF_aa"):
        st["kld_rc"][arm] = run([tool(d, "llama-perplexity")] + common + ["--kl-divergence-base", base_f, "--kl-divergence"],
                                os.path.join(OUT, "kld_%s.log" % arm), env=arm_env(d, arm), timeout=1800)
    try:
        os.remove(base_f)
    except OSError:
        pass


BENCH_ARMS = ["OFF", "ON", "OFF_aa", "ONX"]
# Williams 4x4: each arm takes each position once per 4 rounds and follows every other arm exactly once (first-order carryover)
WILLIAMS = [[0, 1, 3, 2], [1, 2, 0, 3], [2, 3, 1, 0], [3, 0, 2, 1]]


def order_for(rd):
    return [BENCH_ARMS[i] for i in WILLIAMS[rd % 4]]


def bench_phase(d, mpath, tail, senv, threads, rounds, deadline, st):
    wiki, idp = prompts()
    rows = []
    for rd in range(rounds):
        if rd >= 2 and time.time() + 10 * 60 > deadline:
            st["warn"].append("bench: stopped after %d rounds (budget)" % rd); break
        for arm in order_for(rd):
            tag = "%s_r%d" % (arm, rd)
            s = Server(d, mpath, tail, senv, arm, tag, threads)
            row = {"round": rd, "arm": arm}
            try:
                if not s.wait():
                    row["error"] = "server not healthy rc=%s" % s.p.poll(); continue
                row["load_s"] = s.load_s
                s.complete("Hello", 8)  # warm-up (pipelines, first-use)
                off = 30000 + 9000 * rd   # same text for every arm of a round, new text each round
                p8 = tok_slice(s, wiki[off:], 8192)
                pp = []
                for _ in range(2):
                    tm = s.complete(p8, 1)["timings"]
                    pp.append({"n": tm.get("prompt_n"), "ms": tm.get("prompt_ms"), "tps": tm.get("prompt_per_second")})
                row["pp8k"] = pp
                tm = s.complete("Write a long, detailed story about a lighthouse keeper and the sea.", 256)["timings"]
                row["d0"] = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second")}
                p16 = tok_slice(s, wiki[200000 + 70000 * rd:], 16384) + "\n\nContinue the text above:"
                tm = s.complete(p16, 128)["timings"]
                row["d16k"] = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"), "prompt_n": tm.get("prompt_n"),
                               "pp_tps": tm.get("prompt_per_second"), "prompt_ms": tm.get("prompt_ms"), "predicted_ms": tm.get("predicted_ms")}
                # attribution: decode at depth 16K after an idle gap, prompt from the cache (only the tail re-evaluated)
                time.sleep(COOL_S)
                r = s.complete(p16, 128, cache_prompt=True)
                tm = r["timings"]
                row["d16k_cool"] = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"), "prompt_n": tm.get("prompt_n"),
                                    "md5": hashlib.md5(r["content"].encode("utf-8")).hexdigest()}
                ident = {}
                for k, pr in idp.items():
                    r = s.complete(pr, 64)
                    ident[k] = {"md5": hashlib.md5(r["content"].encode("utf-8")).hexdigest(), "prompt_n": r.get("timings", {}).get("prompt_n"),
                                "head": r["content"][:80]}
                row["ident"] = ident
            except Exception as ex:  # noqa: BLE001
                row["error"] = "%s: %s" % (type(ex).__name__, ex)
            finally:
                s.stop()
                rows.append(row)
                log("bench", tag, json.dumps({k: v for k, v in row.items() if k != "ident"})[:500])
    st["bench_rows"] = rows


def kill_switch_probe(d, mpath, tail, senv, threads, st):
    """GGML_VK_SITU=0 must print the engagement line with 'off' and load like stock (no fused pipeline)."""
    s = Server(d, mpath, tail, senv, "KILL0", "KILL0", threads)
    ok = False
    try:
        ok = s.wait()
        if ok:
            s.complete("Hello", 4)
    finally:
        s.stop()
    st["kill0_healthy"] = ok


# ------------------------------------------------------------------ main
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", choices=("linux", "windows"), required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--budget-min", type=float, default=120)
    ap.add_argument("--threads", type=int, default=8, help="explicit --threads on every server arm (logged)")
    ap.add_argument("--bins", default=None, help="dry run: prebuilt bin dir (skips build)")
    ap.add_argument("--model-dir", default=None, help="dry run: dir with the three GGUFs (skips download, relaxes the device gate)")
    ap.add_argument("--model-file", default=None, help="dry run: serve this GGUF instead of Inkling (tiny model)")
    ap.add_argument("--studio-src", default=None)
    ap.add_argument("--cap-py", default=None)
    ap.add_argument("--phases", default="capture,ops,logger,kld,bench")
    ap.add_argument("--vk-visible", default=None, help="dry run on lavapipe: GGML_VK_VISIBLE_DEVICES value")
    ap.add_argument("--tail", default=None, help="dry run: server argv tail instead of the capture / fallback (shlex string)")
    a = ap.parse_args()
    if a.vk_visible is not None:
        os.environ["GGML_VK_VISIBLE_DEVICES"] = a.vk_visible
    W = os.path.abspath(a.work)
    OUT = os.path.join(W, "out")
    for sub in ("out", "dl", "m", "bins", "build"):
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    deadline = T0 + a.budget_min * 60
    st = {"tag": TAG, "os": a.os, "switch": SW, "threads": a.threads, "rounds": a.rounds, "void": [], "warn": [],
          "model": "%s@%s/%s" % (INK, INKR, FILES[0][0])}

    def done(rc):
        st["elapsed_s"] = round(time.time() - T0)
        json.dump(st, open(os.path.join(OUT, "vks_status.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(OUT, "vks_log.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "summarize.py"), OUT], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        log("summarize rc=%d" % r.returncode, (r.stdout + r.stderr)[-1500:])
        return rc

    st["free_gb_start"] = round(free_gb(W), 1)
    if not a.model_dir and st["free_gb_start"] < 45:
        st["void"].append("free disk %.1f GB < 45 GB" % st["free_gb_start"]); return done(3)
    mdir = a.model_dir or os.path.join(W, "m")
    mres = {}

    def dl():
        mres["r"] = [fetch("https://huggingface.co/%s/resolve/%s/%s" % (INK, INKR, f), os.path.join(mdir, f), s, n) for f, s, n in FILES]
    th = None
    if not a.model_dir:
        th = threading.Thread(target=dl, daemon=True); th.start()
    cap = {}
    tc = None
    if "capture" in a.phases.split(",") and not a.cap_py:  # ROCm torch + Studio deps install overlaps the build and the download
        tc = threading.Thread(target=lambda: cap.update(r=capture_python(W)), daemon=True); tc.start()
    d = a.bins or build(W, st)
    if d is None:
        return done(3)
    r = subprocess.run([tool(d, "llama-server"), "--list-devices"], capture_output=True, text=True, env=arm_env(d, "OFF"), timeout=300,
                       encoding="utf-8", errors="replace")
    devl = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if "Vulkan" in ln]
    st["device_lines"] = devl
    log("devices", devl)
    if not any("Vulkan0" in ln for ln in devl):
        st["void"].append("no Vulkan0 device: %s" % devl); return done(3)
    if not a.model_dir and not any(("8060s" in ln.lower() or "gfx1151" in ln.lower()) for ln in devl if "Vulkan0" in ln):
        st["void"].append("Vulkan0 is not a Radeon 8060S: %s" % devl); return done(3)
    ph = set(a.phases.split(","))
    if "ops" in ph:
        ops_phase(d, st)
    if th is not None:
        th.join()
        bad = [m for ok, m in mres["r"] if not ok]
        log("models", [m for _, m in mres["r"]])
        if bad:
            st["void"].append("model: %s" % bad); return done(3)
    mpath = a.model_file or os.path.join(mdir, FILES[0][0])
    if tc is not None:
        tc.join()
        a.cap_py, st["capture_torch"] = cap.get("r", (None, "-"))
    tail, senv = (studio_capture(W, d, mdir, st, a.studio_src, a.cap_py) if "capture" in ph
                  else ([x.replace("@D:", mdir + os.sep) for x in FALLBACK], {}))
    if a.tail is not None:
        import shlex
        tail = shlex.split(a.tail)
        st["studio"] = dict(st.get("studio") or {}, source="dryrun-tail", tail=tail)
    elif "capture" not in ph:
        st["studio"] = {"source": "fallback", "tail": tail}
    if "logger" in ph:
        logger_phase(d, mpath, tail, senv, a.threads, st)
    if "kld" in ph:
        kld_phase(W, d, mpath, st)
    if "bench" in ph:
        kill_switch_probe(d, mpath, tail, senv, a.threads, st)
        bench_phase(d, mpath, tail, senv, a.threads, a.rounds, deadline, st)
    return done(0)


if __name__ == "__main__":
    sys.exit(main())
