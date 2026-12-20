#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r157vk.py: o1 r157 gfx1151 Vulkan bundle (AMD CI Linux RADV + Windows 11 AMD Vulkan). QUEUE_VERIFY rows 199 + 201 + rider a1 r42.

Source = public unslothai/llama.cpp release source b13171-mix-036ab38 (r14.2, sha256 checked) + r157vk-all.patch (sha checked):
  24a  GGML_VK_NVFP4_MMVQ=1  (arm V199)  g15 r24, ported to r14.2: NVFP4 x Q8x2 2-slice residual integer-dot mat-vec + K >= 512
                                          (admits Inkling ffn_down_exps K 1152; MOE_DOWN_SUM backs off where it applies)
  24c  GGML_VK_RDNA_MMV_TUNE=1 (arm V201) g15 r24: RDNA3/4 4-wave mat-vec (K >= 1024), MMVQ K >= 512 gate, K 256 4-row K-quants
                                          (hunks 3/4 re-placed: plain git apply lands them in each other's function on r14.2)
  42   GGML_VK_INK_BIAS=1      (arm B42)  a1 r42: Inkling relative-bias PAD x MUL_MAT + SUB fused (CM1, 8060S only, 65 <= T <= 512)
  ALL  all three switches; S = none; S_aa = none (A/A repeat). Every switch default off; one binary, arms differ only in env.
  r157t test cases (24a / 24c shapes in test-backend-ops) + a1's test-vk-ink-bias target.
Engagement: each switch prints one dispatch-time GGML_LOG_WARN (WARN shows at the default log level, the --fit probe never
dispatches), grepped in every server log, every KLD log and every op run.
Phases: build (Vulkan; model + capture venv in threads) -> device gate -> ops (test-backend-ops on the touched ops: S and every ON
config) -> ink test (test-vk-ink-bias T 64/65/508/512/513, off vs B42 / ALL, plain + "round", byte compare) -> Studio plan-only argv
capture (public unsloth main) -> A/A probe (2 warm-ups + 3 S launches, d0 spread > 2% = BADHOST) -> fit-on probe (Studio argv with
--fit on, V199 + ALL: the engagement line must still print) -> KLD A (-c 512 -b 512 -ub 4, 16 chunks: S base; V199 V201 ALL S_aa) and
KLD B (-ub 512, 24 chunks: S base; B42 ALL S_aa) -> eng pass (one launch per arm) -> matrix (3 rounds forward / reversed /
interleaved, fresh server per launch; pp8k d0 d16k + 2 greedy ident prompts) -> summ157vk.py.
  python -u r157vk.py --work DIR --os linux|windows [--rounds 3] [--budget-min 120] [--threads 8]
         dry run: --bins-vk D --model-dir D --no-capture
Exit 0 = status written (out/r157_status.json, out/SUMMARY157.md, out/verdict157.json); 3 = VOID before any measurement.
"""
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
DIFF, DIFF_SHA = "r157vk-all.patch", "616e77fbff5133603827040a89dfbfc0a134e4662de77ae2501da233842a0698"
TORCH_IDX = ["https://repo.amd.com/rocm/whl/gfx1151/", "https://repo.amd.com/rocm/whl-multi-arch/"]
CAP_DEPS = ["fastapi", "pydantic", "structlog", "huggingface_hub>=1.32", "psutil", "gguf", "json5", "jinja2", "httpx", "packaging",
            "typer", "cryptography", "pyjwt", "python-multipart", "pyyaml", "requests", "sqlalchemy", "aiofiles", "uvicorn", "orjson"]
TARGETS = ["llama-server", "llama-perplexity", "test-backend-ops", "test-vk-ink-bias"]
HF = "https://huggingface.co/%s/resolve/%s/%s"
MODELS = [("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
           "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736),
          ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "dspark-Inkling-2-Mini-Q8_0.gguf",
           "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0", 503889952),
          ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "dspark-Inkling-2-Mini-Q8_0_Old.gguf",
           "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773", 402278560)]
E_NV, E_RT, E_IB = "GGML_VK_NVFP4_MMVQ", "GGML_VK_RDNA_MMV_TUNE", "GGML_VK_INK_BIAS"
ARM_ENV = {"S": {}, "S_aa": {}, "V199": {E_NV: "1"}, "V201": {E_RT: "1"}, "B42": {E_IB: "1"}, "ALL": {E_NV: "1", E_RT: "1", E_IB: "1"}}
ARMS = ["S", "V199", "V201", "B42", "ALL", "S_aa"]
ARM_ENV_KEYS = {k for v in ARM_ENV.values() for k in v}
# dispatch-time engagement lines (the exact text the patches print)
SW_LINE = {E_NV: r"NVFP4 x Q8x2 2-slice integer-dot (mat-vec|MUL_MAT_ID) engaged",
           E_RT: r"RDNA3/4 (mat-vec|MUL_MAT_ID) tuning engaged",
           E_IB: r"Inkling relative-bias MUL_MAT\+SUB fused \(INK_BIAS_SUB\) engaged"}
# (switch config name, op, params regex) ; every ON config also runs with every switch it lacks off (S memo)
OPS = [("V199", "MUL_MAT", r"type_a=nvfp4,"), ("V199", "MUL_MAT_ID", r"type_a=nvfp4,"),
       ("V201", "MUL_MAT", r"type_a=(q2_K|q3_K|q4_K|q5_K|q6_K|q8_0|f16|bf16),type_b=f32,m=(128|256|1024|4096),n=[1-4],k=(256|512|1024|2048),"),
       ("V201", "MUL_MAT_ID", r"type_a=(q2_K|q3_K|q4_K|q5_K|q6_K),type_b=f32,n_mats=8,n_used=4,b=0,m=128,n=[1-4],k=256,"),
       ("ALL", "MUL_MAT", r"type_a=(nvfp4|q2_K|q3_K|q4_K|q5_K|q6_K|q8_0|f16|bf16),type_b=f32,m=(128|256|1024|4096),n=[1-8],k=(256|448|512|1024|1152|2048|2304),"),
       ("ALL", "MUL_MAT_ID", r"type_a=(nvfp4|q2_K|q3_K|q4_K|q5_K|q6_K),type_b=f32,n_mats=8,n_used=4,b=0,m=128,")]
INK_T = [64, 65, 508, 512, 513]
DEV = "Vulkan0"
DROP = {"-m": 1, "--model": 1, "--port": 1, "--host": 1, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1,
        "--video-ffmpeg-dir": 1, "--threads": 1, "-t": 1, "--metrics": 0}
# used only if the live Studio capture fails (verdict tag ARGV=fallback): r149's captured Linux RADV argv
FALLBACK = ["--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "599296", "-ngl", "-1", "--fit", "off", "--jinja",
            "--verbosity", "4", "--model-draft", "@D:dspark-Inkling-2-Mini-Q8_0.gguf", "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
            "--spec-draft-n-ubatch", "64", "--no-spec-draft-backend-sampling", "--chat-template-kwargs", '{"reasoning_effort": "high"}']
KLD_CFG = {
    # A: -ub 4 so every MoE / dense projection runs the n=4 mat-vec path (24a MMVQ, 24c tuning); 16 chunks as r149
    "A": {"arms": ["V199", "V201", "ALL", "S_aa"], "args": ["-c", "512", "-b", "512", "-ub", "4", "--chunks", "16"]},
    # B: -ub 512 so the Inkling dense projection sees T = 512 (42 engages at 65 <= T <= 512); a1 r42 gate 5 uses 24 chunks
    "B": {"arms": ["B42", "ALL", "S_aa"], "args": ["-c", "512", "-b", "512", "-ub", "512", "--chunks", "24"]},
}
PORT = int(os.environ.get("R157_PORT", "18757"))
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


def prepare_source(W, st):
    ok, msg = fetch(SRC_URL, os.path.join(W, "dl", os.path.basename(SRC_URL)), SRC_SHA)
    log("source", msg)
    if not ok:
        st["void"].append("source: " + msg); return None
    df = os.path.join(HERE, DIFF)
    if hashlib.sha256(open(df, "rb").read()).hexdigest() != DIFF_SHA:
        st["void"].append("%s sha mismatch" % DIFF); return None
    S = os.path.join(W, "src")
    shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(os.path.join(W, "dl", os.path.basename(SRC_URL))) as tf:
        tf.extractall(S)
    S = os.path.join(S, os.listdir(S)[0])
    for c in (["init", "-q"], ["config", "core.autocrlf", "false"]):
        subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if run(["git", "-C", S, "apply", "--whitespace=nowarn", df], os.path.join(OUT, "patch.log")):
        st["void"].append("%s does not apply (patch.log)" % DIFF); return None
    bad = []
    for ln in open(os.path.join(HERE, "src157vk_keyfiles.sha256"), encoding="utf-8"):
        h, f = ln.split()
        if hashlib.sha256(open(os.path.join(S, f), "rb").read().replace(b"\r\n", b"\n")).hexdigest() != h:
            bad.append(f)
    if bad:
        st["void"].append("key files differ from the r157 tree: %s" % bad); return None
    st["src"] = "release %s + %s (sha %s, key files ok)" % (TAG, DIFF, DIFF_SHA[:12])
    return S


def build(W, S, st):
    r = vk_env(W)
    if r is None:
        st["void"].append("vk toolchain"); return None
    env, extra = r
    Bd = os.path.join(W, "build_vk")
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF", "-DGGML_VULKAN=ON"] + extra
    t = time.time()
    if run(["cmake", "-S", S, "-B", Bd] + flags, os.path.join(OUT, "cmake_vk.log"), env=env):
        st["void"].append("cmake vk failed"); return None
    if run(["cmake", "--build", Bd, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_vk.log"), env=env):
        st["void"].append("build vk failed (build_vk.log)"); return None
    d = os.path.join(W, "bins", "vk")
    shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    if not WIN:
        for root, _, files in os.walk(Bd):
            for f in files:
                if ".so" in f and not os.path.exists(os.path.join(d, f)):
                    shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st["build_s"] = round(time.time() - t)
    log("built vk in %d s -> %s" % (st["build_s"], d))
    return d


# ------------------------------------------------------------------ helpers
def tool(d, name):
    return os.path.join(d, name + EXE)


def bin_env(d, arm="S", extra=None):
    e = dict(os.environ)
    if WIN:
        e["PATH"] = d + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = d + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    e.update(ARM_ENV.get(arm, {}))
    e.update(extra or {})
    return e


def http(url, body=None, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def lines_in(txt):
    return {sw: len(re.findall(pat, txt)) for sw, pat in SW_LINE.items()}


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
    py = venv(W, "venv_cap")
    for idx in TORCH_IDX:
        if pip(py, ["--no-deps", "--index-url", idx, "torch"], "torch", timeout=3000):
            pip(py, ["--index-url", idx, "--extra-index-url", "https://pypi.org/simple", "torch", "numpy"], "torch", timeout=3000)
            break
    t = subprocess.run([py, "-c", "import torch;print(torch.__version__, torch.version.hip, torch.cuda.is_available(), "
                        "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"], capture_output=True, text=True, timeout=600)
    log("capture torch: %s %s" % (t.stdout.strip(), t.stderr[-300:]))
    pip(py, ["-q"] + CAP_DEPS, "capdeps")
    return py, t.stdout.strip()


def clean(argv):
    a = argv[1:]; out = []; i = 0
    while i < len(a):
        if a[i] in DROP:
            i += 1 + DROP[a[i]]; continue
        out.append(a[i]); i += 1
    return out


def studio_capture(W, d, mdir, st, src, cap_py):
    res = {"source": "fallback"}
    if src and cap_py:
        try:
            j = os.path.join(OUT, "sargv", "ink.json"); os.makedirs(os.path.dirname(j), exist_ok=True)
            e = bin_env(d); e["PYTHONDONTWRITEBYTECODE"] = "1"
            mp = os.path.join(mdir, MODELS[0][2])
            r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                "--fakebin", tool(d, "llama-server"), "--model", mp, "--ctx", "0", "--spec", "auto", "--label", "ink",
                                "--out-json", j], capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
            open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
            if r.returncode == 0 and os.path.exists(j):
                rj = json.load(open(j, encoding="utf-8"))
                if rj.get("argv"):
                    res.update(source="studio", argv_full=rj["argv"], tail=clean(rj["argv"]),
                               env_added={k: v for k, v in (rj.get("env_added") or {}).items()
                                          if k.startswith(("GGML_", "LLAMA_", "RADV_", "MESA_", "AMD_VULKAN"))
                                          and k not in ARM_ENV_KEYS})
            if res["source"] != "studio":
                res["error"] = "rc=%s %s" % (r.returncode, (r.stdout + r.stderr)[-1500:])
        except Exception as ex:  # noqa: BLE001
            res["error"] = "%s: %s" % (type(ex).__name__, ex)
    else:
        res["error"] = "capture disabled"
    if res["source"] != "studio":
        res["tail"] = [x.replace("@D:", mdir + os.sep) for x in FALLBACK]
        st["warn"].append("ARGV=fallback (%s)" % res.get("error", "?")[:300])
    if DEV not in " ".join(res["tail"]):
        res["tail"] += ["--device", DEV]
    st["studio"] = res
    log("studio argv (%s):" % res["source"], " ".join(res["tail"]))
    return res["tail"], res.get("env_added") or {}


def fit_on(tail):
    """Studio's argv with --fit forced on (the engagement line must survive fit's probe)."""
    t = list(tail)
    if "--fit" in t and t.index("--fit") + 1 < len(t):
        t[t.index("--fit") + 1] = "on"
    else:
        t += ["--fit", "on"]
    return t


# ------------------------------------------------------------------ ops
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_ops(txt):
    """per-case lines (ANSI colour stripped: r149's parser counted 0 because the OK / FAIL words are coloured) + the N/M summary"""
    txt = ANSI.sub("", txt)
    res = []   # a list, not a dict: test-backend-ops can list the same case twice (r157t overlaps stock shapes)
    for m in re.finditer(r"^\s+([A-Z_0-9]+)\((.*)\): (OK|FAIL|not supported)", txt, re.M):
        res.append(("%s(%s)" % (m.group(1), m.group(2)), m.group(3)))
    sm = re.search(r"^\s+(\d+)/(\d+) tests passed", txt, re.M)
    return res, ((int(sm.group(1)), int(sm.group(2))) if sm else None)


def ops_phase(d, st):
    """test-backend-ops eval per (switch config, op, params) vs S on the same filter (S memo). Gate: ON ran > 0 cases, the per-case
    count matches the N/M summary, ON failures are a subset of S's, ON crashed only if S crashed too, the engagement line of every
    switch in the config printed (the filters are chosen so each switch has a case it changes)."""
    out, memo = {}, {}

    def one(op, pf, arm, tag):
        f = os.path.join(OUT, "ops", "%s.txt" % tag); os.makedirs(os.path.dirname(f), exist_ok=True)
        rc = run([tool(d, "test-backend-ops"), "test", "-b", DEV, "-o", op, "-p", pf], f, env=bin_env(d, arm), timeout=2400)
        txt = open(f, encoding="utf-8", errors="replace").read()
        p, sm = parse_ops(txt)
        return {"rc": rc, "ok": sum(v == "OK" for _, v in p), "fail": sorted({k for k, v in p if v == "FAIL"}),
                "nfail": sum(v == "FAIL" for _, v in p), "unsupported": sum(v == "not supported" for _, v in p), "summary": sm,
                "eng": lines_in(txt)}
    for n, (arm, op, pf) in enumerate(OPS):
        key = "%s %s %s" % (arm, op, pf)
        if (op, pf) not in memo:
            memo[(op, pf)] = one(op, pf, "S", "%02d_%s_S" % (n, op))
        r = {"S": dict(memo[(op, pf)]), "ON": one(op, pf, arm, "%02d_%s_%s" % (n, op, arm))}
        new = sorted(set(r["ON"]["fail"]) - set(r["S"]["fail"]))
        r["new_fail"] = new[:20]
        sm = r["ON"]["summary"]
        r["summary_ok"] = sm is not None and sm[0] == r["ON"]["ok"] and sm[1] == r["ON"]["ok"] + r["ON"]["nfail"]
        r["eng_ok"] = all(r["ON"]["eng"].get(sw, 0) > 0 for sw in ARM_ENV[arm] if sw != E_IB)   # 42 has no op case: ink test
        r["leak"] = any(v > 0 for v in r["S"]["eng"].values())
        r["ok_gate"] = r["ON"]["ok"] > 0 and not new and (r["ON"]["rc"] == 0 or r["S"]["rc"] != 0) and r["summary_ok"] and not r["leak"]
        r["S"]["fail"] = r["S"]["fail"][:20]; r["ON"]["fail"] = r["ON"]["fail"][:20]
        out[key] = r
        log("ops", key, json.dumps({a: {k: v for k, v in r[a].items() if k != "fail"} for a in ("S", "ON")}), "new_fail", len(new),
            "eng_ok", r["eng_ok"])
    st["ops"] = out


def ink_test(d, st):
    """a1 r42 gate 1: test-vk-ink-bias T out.bin [round]; off vs B42 / ALL; byte compare; dispatch line at 65 / 508 / 512 only."""
    res = {}
    for rnd in ("", "round"):
        for T in INK_T:
            row = {}
            for arm in ("S", "B42", "ALL"):
                f = os.path.join(OUT, "ink_test", "T%d%s_%s.bin" % (T, "r" if rnd else "", arm)); os.makedirs(os.path.dirname(f), exist_ok=True)
                lf = f[:-4] + ".log"
                rc = run([tool(d, "test-vk-ink-bias"), str(T), f] + ([rnd] if rnd else []), lf, env=bin_env(d, arm), timeout=600)
                txt = open(lf, encoding="utf-8", errors="replace").read()
                h = hashlib.sha256(open(f, "rb").read()).hexdigest() if os.path.exists(f) else None
                row[arm] = {"rc": rc, "sha": h, "eng": lines_in(txt).get(E_IB, 0)}
            want = 65 <= T <= 512
            row["same"] = row["S"]["sha"] is not None and row["S"]["sha"] == row["B42"]["sha"] == row["ALL"]["sha"]
            row["ok"] = (all(row[a]["rc"] == 0 for a in ("S", "B42", "ALL")) and row["same"] and row["S"]["eng"] == 0
                         and all((row[a]["eng"] > 0) == want for a in ("B42", "ALL")))
            res["T%d%s" % (T, "_round" if rnd else "")] = row
    st["ink_test"] = {"cases": res, "ok_gate": all(r["ok"] for r in res.values()) and len(res) == 2 * len(INK_T)}
    log("ink test", json.dumps({k: (v["ok"], v["B42"]["eng"], v["B42"]["rc"]) for k, v in res.items()}), "gate", st["ink_test"]["ok_gate"])


# ------------------------------------------------------------------ server + scenarios
class Server:
    def __init__(self, d, mpath, tail, senv, arm, tag, threads):
        self.lf = os.path.join(OUT, "srv", "srv_%s.log" % tag); os.makedirs(os.path.dirname(self.lf), exist_ok=True)
        vb = [] if ("--verbosity" in tail or "-lv" in tail) else ["--verbosity", "4"]
        self.cmd = [tool(d, "llama-server"), "-m", mpath] + tail + vb + ["--threads", str(threads), "--host", "127.0.0.1", "--port", str(PORT)]
        e = bin_env(d, arm, senv)
        self.f = open(self.lf, "w", encoding="utf-8", errors="replace")
        self.f.write("$ arm=%s env=%s %s\n" % (arm, json.dumps({k: e[k] for k in sorted(ARM_ENV_KEYS) if k in e}), " ".join(self.cmd))); self.f.flush()
        self.t0 = time.time()
        self.p = subprocess.Popen(self.cmd, stdout=self.f, stderr=subprocess.STDOUT, env=e)
        self.load_s = None

    def wait(self, limit=1500):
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


WIKI = None


def wiki():
    global WIKI
    if WIKI is None:
        WIKI = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()
    return WIKI


def tok_slice(text, n_tok):
    try:
        toks = http("http://127.0.0.1:%d/tokenize" % PORT, {"content": text[:n_tok * 8]}).get("tokens", [])
        if len(toks) >= n_tok:
            return http("http://127.0.0.1:%d/detokenize" % PORT, {"tokens": toks[:n_tok]}).get("content", text[:n_tok * 4])
    except Exception:  # noqa: BLE001
        pass
    return text[:n_tok * 4]


IDENT = {"id_a": "The history of the lighthouse on the northern cape begins in 1821, when",
         "id_b": "Write a Python function that returns the n-th Fibonacci number, then explain it:"}


def scenarios(s, scen, rd):
    w = wiki(); row = {}
    s.complete("Hello", 8)  # warm-up (first-use pipelines)
    for sc in scen:
        if sc == "pp8k":
            p8 = tok_slice(w[30000 + 9000 * rd:], 8192); pp = []
            for _ in range(2):
                tm = s.complete(p8, 1)["timings"]
                pp.append({"n": tm.get("prompt_n"), "tps": tm.get("prompt_per_second")})
            row["pp8k"] = {"tps": max(x["tps"] or 0 for x in pp), "runs": pp}
        elif sc == "d0":
            r = s.complete("Write a long, detailed story about a lighthouse keeper and the sea.", 256)
            tm = r["timings"]; row["d0"] = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"), "md5": md5(r["content"])}
        else:
            depth = 16384
            p = tok_slice(w[(200000 + 40000 * rd) % max(1, len(w) - depth * 5):], depth) + "\n\nContinue the text above:"
            r = s.complete(p, 128)
            tm = r["timings"]
            row[sc] = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"), "prompt_n": tm.get("prompt_n"),
                       "pp_tps": tm.get("prompt_per_second"), "md5": md5(r["content"])}
    row["ident"] = {k: md5(s.complete(p, 64)["content"]) for k, p in IDENT.items()}
    return row


def launch(d, mpath, tail, senv, arm, tag, threads, scen, rd):
    s = Server(d, mpath, tail, senv, arm, tag, threads)
    row = {"arm": arm, "round": rd, "tag": tag}
    try:
        if not s.wait():
            row["error"] = "server not healthy rc=%s" % s.p.poll()
        else:
            row["load_s"] = s.load_s
            row.update(scenarios(s, scen, rd))
    except Exception as ex:  # noqa: BLE001
        row["error"] = "%s: %s" % (type(ex).__name__, ex)
    finally:
        s.stop()
    txt = open(s.lf, encoding="utf-8", errors="replace").read()
    row["eng"] = lines_in(txt)
    row["n_threads"] = sorted(set(re.findall(r"n_threads\s*=\s*(\d+)", txt)))
    row["wall_s"] = round(time.time() - s.t0, 1)
    log("launch", tag, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "runs"})
                                   for k, v in row.items() if k not in ("ident",)})[:700])
    return row


def kld_phase(W, d, mpath, st, name):
    cfg = KLD_CFG[name]
    base_f = os.path.join(W, "kld_base_%s.bin" % name)
    common = ["-m", mpath, "-ngl", "99", "-fa", "on", "-dev", DEV, "-f", os.path.join(HERE, "wiki.test.raw")] + cfg["args"]
    lf0 = os.path.join(OUT, "kld_%s_S_base.log" % name)
    res = {"args": common[2:], "base_rc": run([tool(d, "llama-perplexity")] + common + ["--kl-divergence-base", base_f], lf0,
                                               env=bin_env(d, "S"), timeout=3600)}
    res["base_eng"] = lines_in(open(lf0, encoding="utf-8", errors="replace").read())
    if res["base_rc"] == 0:
        for arm in cfg["arms"]:
            lf = os.path.join(OUT, "kld_%s_%s.log" % (name, arm))
            t = time.time()
            res[arm + "_rc"] = run([tool(d, "llama-perplexity")] + common + ["--kl-divergence-base", base_f, "--kl-divergence"], lf,
                                   env=bin_env(d, arm), timeout=3600)
            txt = open(lf, encoding="utf-8", errors="replace").read()
            mk = re.search(r"^Mean\s+KLD:\s+([-0-9.e]+)", txt, re.M)
            tp = re.search(r"^Same top p:\s+([-0-9.e]+)", txt, re.M)
            res[arm] = {"mean_kld": float(mk.group(1)) if mk else None, "same_top_p": float(tp.group(1)) if tp else None,
                        "engaged": lines_in(txt), "fit": bool(re.search(r"common_params_fit|fit ladder", txt)), "s": round(time.time() - t)}
    try:
        os.remove(base_f)
    except OSError:
        pass
    st.setdefault("kld", {})[name] = res
    log("kld", name, json.dumps(res))


def orders(arms, rd):
    k = rd % 3
    if k == 0:
        return list(arms)
    if k == 1:
        return list(reversed(arms))
    return arms[::2] + arms[1::2]


# ------------------------------------------------------------------ main
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", choices=("linux", "windows"), required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=120)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bins-vk", default=None)
    ap.add_argument("--model-dir", default=None, help="dry run: staged models (skips download + device gate)")
    ap.add_argument("--no-capture", action="store_true", help="dry run: fallback argv")
    ap.add_argument("--studio-src", default=None)
    a = ap.parse_args()
    W = os.path.abspath(a.work); OUT = os.path.join(W, "out")
    for sub in ("out", "dl", "m", "bins"):
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    deadline = T0 + a.budget_min * 60
    st = {"tag": TAG, "os": a.os, "threads": a.threads, "rounds": a.rounds, "void": [], "warn": [], "not_run": [], "arms": ARMS,
          "models": ["%s@%s/%s" % (m[0], m[1], m[2]) for m in MODELS], "rows": [], "eng": {}, "diff_sha": DIFF_SHA}

    def done(rc):
        st["elapsed_s"] = round(time.time() - T0)
        json.dump(st, open(os.path.join(OUT, "r157_status.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(OUT, "r157_log.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "summ157vk.py"), OUT], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        log("summ157vk rc=%d" % r.returncode, (r.stdout + r.stderr)[-2500:])
        return rc

    st["free_gb_start"] = round(shutil.disk_usage(W).free / 1e9, 1)
    need_gb = sum(m[4] for m in MODELS) / 1e9 + 25
    if not a.model_dir and st["free_gb_start"] < need_gb:
        st["void"].append("free disk %.1f GB < %.0f GB" % (st["free_gb_start"], need_gb)); return done(3)
    mdir = a.model_dir or os.path.join(W, "m", "ink")
    ready = {}

    def dl():
        res = [fetch(HF % (repo, rev, f), os.path.join(mdir, f), sha, size) for repo, rev, f, sha, size in MODELS]
        log("models", [m for _, m in res])
        ready["ink"] = all(ok for ok, _ in res)
    th = None
    if a.model_dir:
        ready["ink"] = True
    else:
        th = threading.Thread(target=dl, daemon=True); th.start()
    cap = {}
    tc = None
    if not a.no_capture:
        tc = threading.Thread(target=lambda: cap.update(r=capture_python(W)), daemon=True); tc.start()
    d = a.bins_vk
    if not d:
        S = prepare_source(W, st)
        if S is None:
            return done(3)
        d = build(W, S, st)
        if d is None:
            return done(3)
    r = subprocess.run([tool(d, "llama-server"), "--list-devices"], capture_output=True, text=True, env=bin_env(d),
                       timeout=300, encoding="utf-8", errors="replace")
    devl = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if DEV in ln]
    st["devices"] = devl
    log("devices", devl)
    if not devl or (not a.model_dir and not any("8060s" in x.lower() for x in devl)):
        st["void"].append("no Radeon 8060S Vulkan device (%s)" % devl); return done(3)
    ops_phase(d, st)
    ink_test(d, st)
    src = None
    if tc is not None:
        tc.join()
        cap_py, st["capture_torch"] = cap.get("r", (None, "-"))
        try:
            src = a.studio_src or os.path.join(W, "unsloth")
            if not a.studio_src and not os.path.isdir(src):
                subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
            st["studio_commit"] = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
        except Exception as ex:  # noqa: BLE001
            st["warn"].append("studio clone failed: %s" % ex); src = None
    else:
        cap_py = None
    while "ink" not in ready and th is not None and th.is_alive():
        time.sleep(10)
    if not ready.get("ink"):
        st["void"].append("model download failed"); return done(3)
    mp = os.path.join(mdir, MODELS[0][2])
    tail, senv = studio_capture(W, d, mdir, st, src, cap_py)
    # ---- A/A probe: 2 warm-ups + 3 S launches, d0 spread
    for i in range(2):
        launch(d, mp, tail, senv, "S", "aa_warm%d" % i, a.threads, ["d0"], 0)
    aa = [launch(d, mp, tail, senv, "S", "aa%d" % i, a.threads, ["d0"], i) for i in range(3)]
    v = [x["d0"]["tps"] for x in aa if x.get("d0", {}).get("tps")]
    spread = (max(v) - min(v)) / stt.median(v) * 100 if len(v) == 3 else None
    st["aa"] = {"d0_tps": v, "spread_pct": spread, "md5": sorted({x.get("d0", {}).get("md5") for x in aa})}
    st["badhost"] = badhost = spread is None or spread > 2.0
    log("A/A probe", json.dumps(st["aa"]), "BADHOST" if badhost else "ok")
    # ---- fit-on probe: Studio argv with --fit on; the 24a / 24c / 42 lines must print (decode only; 42 needs a 65+ token prompt)
    st["fit_on"] = {}
    ft = fit_on(tail)
    for arm in ("V199", "ALL"):
        r = launch(d, mp, ft, senv, arm, "fiton_%s" % arm, a.threads, ["d0"], 0)
        txt = open(os.path.join(OUT, "srv", "srv_fiton_%s.log" % arm), encoding="utf-8", errors="replace").read()
        st["fit_on"][arm] = {"lines": r["eng"], "error": r.get("error"), "fit_ran": bool(re.search(r"common_params_fit|fit ladder", txt)),
                             "argv_fit": "on"}
    # ---- KLD (correctness: runs on a BADHOST too)
    kld_phase(W, d, mp, st, "A")
    kld_phase(W, d, mp, st, "B")
    if badhost:
        st["not_run"].append("timing matrix: BADHOST (A/A d0 spread > 2%)")
        return done(0)
    # ---- eng pass (one launch per arm; pp8k so 42 sees 512-token ubatches, d0 for the decode switches) + matrix
    t_eng = time.time()
    for arm in ARMS:
        if arm == "S_aa":
            continue
        r = launch(d, mp, tail, senv, arm, "eng_%s" % arm, a.threads, ["pp8k", "d0"], 0)
        st["eng"][arm] = {"lines": r["eng"], "error": r.get("error"), "md5": r.get("d0", {}).get("md5"), "ident": r.get("ident")}
    per_launch = (time.time() - t_eng) / (len(ARMS) - 1)
    keep = []
    for arm in ARMS:
        sws = list(ARM_ENV[arm])
        e = st["eng"].get(arm, {})
        if not sws or all(e.get("lines", {}).get(sw, 0) > 0 for sw in sws):
            keep.append(arm)
        else:
            st["warn"].append("%s: an engagement line is missing in the eng pass -> left out of the matrix" % arm)
    st["eng"]["matrix_arms"] = keep
    rows, est = [], None
    for rd in range(a.rounds):
        t_r = time.time()
        need = est or per_launch * len(keep) * 2.2
        if time.time() + need > deadline:
            st["not_run"].append("rounds %d..%d (budget)" % (rd, a.rounds - 1)); break
        for arm in orders(keep, rd):
            rows.append(launch(d, mp, tail, senv, arm, "%s_r%d" % (arm, rd), a.threads, ["pp8k", "d0", "d16k"], rd))
        est = time.time() - t_r
        st["rows"] = rows
        json.dump(st, open(os.path.join(OUT, "r157_status.json"), "w", encoding="utf-8"), indent=1)
    st["rows"] = rows
    return done(0)


if __name__ == "__main__":
    sys.exit(main())
