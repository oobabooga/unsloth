#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r247vk.py: ws33 row 247 (LLAMA_KV_LEND, KV-tail lending to the MoE cache) on AMD CI gfx1151 Vulkan (Linux RADV / Windows).

Build: public unslothai/llama.cpp release source b13171-mix-036ab38 (r14.2, sha256 checked) + kv-lend.patch (sha256 checked,
commit 361c3b9 of the row 247 step 1 tree), Vulkan via the LunarG SDK (build/fetch machinery from o1 r189's r254vk.py).
Models: public, pinned revisions, sha256 = LFS oid, no token.
Studio: main (public clone) captures its own natural-size Vulkan argv per model on this host (plan only, studio_argv_real.py).
12 GB emulation (the 8060S shares system memory): Studio's own 12 GB plan (step 0, the argv used on the 5090 runs) with
--fit on --fit-target = Vulkan0 free (llama-server --list-devices) - budget_mib (budget = the 5090 plan's device budget),
--device Vulkan0; the gemma MTP draft is kept only if Studio's Vulkan capture uses draft-mtp too.
Arms per group (one binary, env only): A (stock), LEND (LLAMA_KV_LEND=20480), A_aa (A again); 3 rotated rounds, fresh server
per launch. Scenarios: d0, chat (3 turns), d32k (two rounds' d16k text, ~31k tokens: crosses LEND's 20480 cells -> growth).
Then, if time remains, a natural-size probe per model (Studio's own Vulkan argv): A_nat and LEND_nat, d0 + chat, 1 round.
  python -u r247vk.py --work DIR --os linux|windows [--rounds 3] [--budget-min 140]
Exit 0 = status written (out/r247_status.json, out/SUMMARY247.md, out/verdict247.json); 3 = VOID before any measurement.
"""
import argparse, hashlib, json, os, platform, re, shutil, signal, statistics, subprocess, sys, tarfile, threading, time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
for k in [k for k in os.environ if k.startswith(("GGML_VK_", "GGML_HIP_", "GGML_CUDA_", "LLAMA_ARG_", "LLAMA_MTP_", "LLAMA_KV_LEND"))]:
    os.environ.pop(k)
WIN = platform.system() == "Windows"
EXE = ".exe" if WIN else ""
SDKVER = "1.4.363.1"
TAG = "b13171-mix-036ab38"
SRC_URL = "https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG)
SRC_SHA = "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2"
DIFF, DIFF_SHA = "kv-lend.patch", "571a04ccf07047e5ce3511d0aae41f9650784bb88fe7d69c69525ab1516cd281"
TORCH_IDX = ["https://repo.amd.com/rocm/whl/gfx1151/", "https://repo.amd.com/rocm/whl-multi-arch/"]
CAP_DEPS = ["fastapi", "pydantic", "structlog", "huggingface_hub>=1.32", "psutil", "gguf", "json5", "jinja2", "httpx", "packaging",
            "typer", "cryptography", "pyjwt", "python-multipart", "pyyaml", "requests", "sqlalchemy", "aiofiles", "uvicorn", "orjson"]
HF = "https://huggingface.co/%s/resolve/%s/%s"
G_REPO, G_REV = "unsloth/gemma-4-26B-A4B-it-GGUF", "c099eb48e663fd284577b04978a94ffccb261841"
I_REPO, I_REV = "unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1"
MODELS = [(G_REPO, G_REV, "gemma4", "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c", 17010980576),
          (G_REPO, G_REV, "gemma4", "mtp-gemma-4-26B-A4B-it.gguf", "6326fb9f5e487aa8dcdd313a091e3c67724cb2a666ec3b7d2895b5b26d93ed1b", 461766816),
          (G_REPO, G_REV, "gemma4", "mmproj-F16.gguf", "418a6d8723067cd712235facbbc5cba6c8fbbd413fc1292d2aace5a027d5a42f", 1193058784),
          (I_REPO, I_REV, "inkling", "Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736),
          (I_REPO, I_REV, "inkling", "mmproj-F16.gguf", "3bff75ffeb2d6e0371ba7bd42e30d26a7d98aea681fa44b03b5a20891cfa2c5f", 639348160)]
LEND_CELLS = "20480"
ARM_ENV = {"A": {}, "LEND": {"LLAMA_KV_LEND": LEND_CELLS}, "A_aa": {}}
ARMS = ["A", "LEND", "A_aa"]
DEV = "Vulkan0"
# Studio's 12 GB Auto plans (Studio main 906168d, row 247 step 0, task 1029; identical to outputs/row247_step1/kit/cfg247s*.json)
GROUPS = [
    {"name": "g12", "model": "gemma4", "main": "gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "budget_mib": 11148,
     "argv": ["--parallel", "2", "--flash-attn", "on", "--no-context-shift", "-c", "133888", "--ubatch-size", "1120", "--cache-ram", "8805",
              "--video-fps", "1", "--video-timestamp-interval", "2000", "--fit", "on", "--metrics", "--kv-unified", "--fit-target", "0",
              "--jinja", "--verbosity", "4", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
              "--model-draft", "@M@/mtp-gemma-4-26B-A4B-it.gguf", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
              "--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": false}', "--mmproj", "@M@/mmproj-F16.gguf",
              "--ctx-checkpoints", "30", "--load-mode", "none", "--no-mmproj-offload", "--moe-cache-mib", "auto"],
     "env": {"LLAMA_MOE_CACHE_GEMMA_DMA": "1", "LLAMA_GRAMMAR_INDEX": "1", "LLAMA_GRAMMAR_TILES": "1"}},
    {"name": "i12", "model": "inkling", "main": "Inkling-2-Mini-UD-Q4_K_XL.gguf", "budget_mib": 10636,
     "argv": ["--parallel", "2", "--flash-attn", "on", "--no-context-shift", "-c", "135680", "--ubatch-size", "2048",
              "--video-fps", "1", "--video-timestamp-interval", "2000", "--fit", "on", "--metrics", "--kv-unified", "--fit-target", "0",
              "--jinja", "--verbosity", "4", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0",
              "--spec-type", "ngram-mod", "--spec-ngram-mod-n-match", "24", "--spec-ngram-mod-n-min", "48", "--spec-ngram-mod-n-max", "64",
              "--chat-template-kwargs", '{"reasoning_effort": "high"}', "--mmproj", "@M@/mmproj-F16.gguf",
              "--load-mode", "none", "--no-mmproj-offload", "--moe-cache-mib", "auto"],
     "env": {"LLAMA_MOE_CACHE_INKLING_DMA": "1"}},
]
DROP = {"-m": 1, "--model": 1, "--port": 1, "--host": 1, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1,
        "--video-ffmpeg-dir": 1}
PORT = int(os.environ.get("R247_PORT", "18747"))
T0 = time.time()
LOGL = []
OUT = None
GROW = re.compile(r"KV lend: growth (\d+) \(([^,]+), need (\d+)\): (\d+) -> (\d+) of (\d+) cells, device KV ([\d.]+) -> ([\d.]+) MiB, "
                  r"MoE cache ([\d.]+) -> ([\d.]+) MiB, compute ([\d.]+) MiB, (?:state|cells copied in place, KV|state API \(packed\),) ([\d.]+) MiB, ([\d.]+) ms")


def log(*a):
    s = "%s [%5.0fs] %s" % (time.strftime("%H:%M:%S"), time.time() - T0, " ".join(str(x) for x in a))
    print(s, flush=True)
    LOGL.append(s)


def fetch(url, dest, sha=None, size=None):
    """sha256-checked download; AMD_CI_CACHE_ROOT per-machine cache (same layout as the r149/r254 kits)."""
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


# ------------------------------------------------------------------ build (r254vk.py machinery)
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
    for ln in open(os.path.join(HERE, "src247vk_keyfiles.sha256"), encoding="utf-8"):
        h, f = ln.split()
        if hashlib.sha256(open(os.path.join(S, f), "rb").read().replace(b"\r\n", b"\n")).hexdigest() != h:
            bad.append(f)
    if bad:
        st["void"].append("key files differ from the 361c3b9 tree: %s" % bad); return None
    st["src"] = "release %s + %s (sha %s, key files = 361c3b9)" % (TAG, DIFF, DIFF_SHA[:12])
    return S


def build(W, S, st):
    r = vk_env(W)
    if r is None:
        st["void"].append("vk toolchain"); return None
    env, extra = r
    Bd = os.path.join(W, "build_vk")
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DGGML_OPENMP=OFF", "-DGGML_VULKAN=ON"] + extra
    t = time.time()
    if run(["cmake", "-S", S, "-B", Bd] + flags, os.path.join(OUT, "cmake_vk.log"), env=env):
        st["void"].append("cmake vk failed"); return None
    if run(["cmake", "--build", Bd, "--target", "llama-server", "-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_vk.log"), env=env):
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


def bin_env(d, extra=None):
    e = dict(os.environ)
    if WIN:
        e["PATH"] = d + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = d + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    for k in [k for k in e if k.startswith("LLAMA_KV_LEND")]:
        del e[k]
    e.update(extra or {})
    return e


def list_free(d):
    try:
        o = subprocess.run([tool(d, "llama-server"), "--list-devices"], capture_output=True, text=True, timeout=300, env=bin_env(d),
                           encoding="utf-8", errors="replace")
        txt = o.stdout + o.stderr
        m = re.search(r"%s: .*?\((\d+) MiB, (\d+) MiB free\)" % DEV, txt)
        return (int(m.group(1)), int(m.group(2)), [ln.strip() for ln in txt.splitlines() if DEV in ln]) if m else (None, None, txt[-800:].splitlines())
    except Exception as e:  # noqa: BLE001
        return (None, None, [repr(e)])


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


def studio_capture(d, mdir, g, src, cap_py):
    res = {"source": "none"}
    if not (src and cap_py):
        res["error"] = "capture unavailable"; return res
    try:
        j = os.path.join(OUT, "sargv", "%s.json" % g["name"]); os.makedirs(os.path.dirname(j), exist_ok=True)
        e = bin_env(d); e["PYTHONDONTWRITEBYTECODE"] = "1"
        r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                            "--fakebin", tool(d, "llama-server"), "--model", os.path.join(mdir, g["main"]), "--ctx", "0", "--spec", "auto",
                            "--label", g["name"], "--out-json", j], capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
        open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
        if r.returncode == 0 and os.path.exists(j):
            rj = json.load(open(j, encoding="utf-8"))
            if rj.get("argv"):
                res.update(source="studio", argv_full=rj["argv"], tail=clean(rj["argv"]),
                           env_added={k: v for k, v in (rj.get("env_added") or {}).items()
                                      if k.startswith(("GGML_", "LLAMA_", "RADV_", "MESA_", "AMD_VULKAN")) and not k.startswith("LLAMA_KV_LEND")})
        if res["source"] != "studio":
            res["error"] = "rc=%s %s" % (r.returncode, (r.stdout + r.stderr)[-1500:])
    except Exception as ex:  # noqa: BLE001
        res["error"] = "%s: %s" % (type(ex).__name__, ex)
    return res


def plan12(g, mdir, cap, fit_target):
    """Studio's 12 GB plan on this device: --fit-target so the fit budget is the 5090 plan's device budget, --device Vulkan0."""
    a = [x.replace("@M@", mdir) for x in g["argv"]]
    note = []
    if "--model-draft" in a and cap.get("source") == "studio" and "draft-mtp" not in " ".join(cap.get("tail") or []):
        i = a.index("--model-draft"); del a[i:i + 2]
        for f in ("--spec-type", "--spec-draft-n-max"):
            if f in a:
                i = a.index(f); del a[i:i + 2]
        note.append("gemma MTP draft dropped: Studio's Vulkan capture does not use draft-mtp")
    a[a.index("--fit-target") + 1] = str(fit_target)
    a += ["--device", DEV]
    env = dict(g["env"]); env.update(cap.get("env_added") or {})
    return a, env, note


# ------------------------------------------------------------------ server facts
def srv_facts(lg):
    try:
        t = open(lg, encoding="utf-8", errors="replace").read()
    except Exception:  # noqa: BLE001
        return {}
    grows = [dict(zip(("n", "why", "need", "from", "to", "of", "kv0", "kv1", "cache0", "cache1", "compute", "state", "ms"),
                      (m.group(1), m.group(2)) + tuple(float(x) for x in m.groups()[2:]))) for m in GROW.finditer(t)]
    return {"oom": len(re.findall(r"out of memory|ErrorOutOfDeviceMemory|OutOfHostMemory|failed to allocate|vk::OutOfDeviceMemoryError", t, re.I)),
            "moe_cache_mib": [float(x) for x in re.findall(r"Vulkan0 MoE cache size =\s*([\d.]+) MiB", t)],
            "moe_cache_lines": re.findall(r"[^\n]*MoE cache size[^\n]*", t)[:4],
            "compute_mib": [float(x) for x in re.findall(r"Vulkan0 compute buffer size =\s*([\d.]+) MiB", t)][:8],
            "kv_mib": [float(x) for x in re.findall(r"Vulkan0 KV buffer size =\s*([\d.]+) MiB", t)][:6],
            "lend_lines": re.findall(r"[^\n]*KV lend[^\n]*", t)[:14],
            "grows": grows,
            "fit_lines": re.findall(r"[^\n]*(?:projected to use|total surplus|cannot meet free memory|n_cpu_moe|override.*CPU)[^\n]*", t)[:6],
            "n_ctx": re.findall(r"n_ctx(?:_seq)?\s*=\s*(\d+)", t)[:4],
            "draft_lines": re.findall(r"[^\n]*draft acceptance[^\n]*", t)[-3:],
            "errors": re.findall(r"[^\n]*(?:GGML_ASSERT|GGML_ABORT|error loading|failed to restore|Segmentation|terminate called)[^\n]*", t)[:6]}


def kill(p):
    try:
        if WIN:
            p.terminate()
        else:
            os.killpg(p.pid, signal.SIGTERM)
        p.wait(60)
    except Exception:  # noqa: BLE001
        try:
            if WIN:
                p.kill()
            else:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait(30)
        except Exception:  # noqa: BLE001
            pass


def launch(d, gname, argv_tail, genv, mpath, arm, rnd, R, scens, rf, extra_env=None):
    import qbench
    name = "%s__%s" % (gname, arm)
    lg = os.path.join(OUT, "srv", "srv_%s_r%d.log" % (name, rnd)); os.makedirs(os.path.dirname(lg), exist_ok=True)
    cmd = [tool(d, "llama-server"), "-m", mpath] + argv_tail + ["--host", "127.0.0.1", "--port", str(PORT)]
    e = dict(genv); e.update(ARM_ENV.get(arm.replace("_nat", ""), {})); e.update(extra_env or {})
    env = bin_env(d, e)
    base = {"group": gname, "arm": arm, "round": rnd}
    tw = time.time()
    while time.time() - tw < 120 and qbench.health(PORT, "/health"):
        time.sleep(3)
    lf = open(lg, "w", encoding="utf-8", errors="replace")
    lf.write("[r247vk] cmd: %s\n[r247vk] env+: %s\n" % (json.dumps(cmd), json.dumps(e))); lf.flush()
    log("LAUNCH", name, "r%d" % rnd)
    t0 = time.time()
    kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WIN else {"start_new_session": True}
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, **kw)
    ok = False
    while time.time() - t0 < 1800:
        if p.poll() is not None:
            break
        if qbench.health(PORT, "/health"):
            ok = True; break
        time.sleep(1)
    load_s = round(time.time() - t0, 1)
    texts = {}
    if not ok:
        rf.write(json.dumps(dict(base, status="no_server", rc=p.poll(), load_s=load_s)) + "\n"); rf.flush()
    else:
        qbench.warmups({"cmd": cmd, "studio_warm": True}, PORT, {}, lf)
        for s in scens:
            try:
                for row in qbench.scenario(PORT, s, R, {}):
                    texts["%s_%s" % (s, row.get("turn"))] = row.pop("text", None)
                    row.pop("txt", None)
                    rf.write(json.dumps(dict(base, status="ok", scen=s, load_s=load_s, **row)) + "\n"); rf.flush()
            except Exception as ex:  # noqa: BLE001
                rf.write(json.dumps(dict(base, status="req_error", scen=s, err=str(ex)[:300], alive=p.poll() is None)) + "\n"); rf.flush()
                if p.poll() is not None:
                    break
    kill(p)
    lf.close()
    facts = srv_facts(lg)
    rf.write(json.dumps(dict(base, status="srv", cmd=cmd, env=e, alive_at_end=ok, **facts)) + "\n"); rf.flush()
    tdir = os.path.join(OUT, "texts"); os.makedirs(tdir, exist_ok=True)
    json.dump(texts, open(os.path.join(tdir, "%s_r%d.json" % (name, rnd)), "w", encoding="utf-8"), indent=0)
    log("DONE", name, "r%d" % rnd, "ok" if ok else "NO_SERVER", "load %.0fs" % load_s, "oom", facts.get("oom"), "moe_cache", facts.get("moe_cache_mib"),
        "grows", [(x["from"], x["to"], x["ms"]) for x in facts.get("grows", [])], "lend", (facts.get("lend_lines") or ["-"])[0][-160:])
    time.sleep(3)
    return time.time() - t0


# ------------------------------------------------------------------ main
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", choices=("linux", "windows"), required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=140)
    ap.add_argument("--bins-vk", default=None)
    ap.add_argument("--model-dir", default=None)
    ap.add_argument("--no-capture", action="store_true")
    ap.add_argument("--vk-moe-cache", action="store_true", help="LLAMA_MOE_CACHE_AUTO_VULKAN=1 in every arm (Vulkan auto otherwise turns the MoE cache off)")
    ap.add_argument("--no-natural", action="store_true")
    a = ap.parse_args()
    W = os.path.abspath(a.work); OUT = os.path.join(W, "out")
    for sub in ("out", "dl", "m", "bins"):
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    deadline = T0 + a.budget_min * 60
    st = {"tag": TAG, "os": a.os, "rounds": a.rounds, "void": [], "warn": [], "not_run": [], "arms": ARMS, "lend_cells": LEND_CELLS, "vk_moe_cache": "--vk-moe-cache" in sys.argv,
          "models": ["%s@%s/%s" % (m[0], m[1], m[3]) for m in MODELS], "diff_sha": DIFF_SHA, "groups": {}}

    def done(rc):
        st["elapsed_s"] = round(time.time() - T0)
        json.dump(st, open(os.path.join(OUT, "r247_status.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(OUT, "r247_log.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "summ247vk.py"), OUT], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        log("summ247vk rc=%d" % r.returncode, (r.stdout + r.stderr)[-3000:])
        return rc

    st["free_gb_start"] = round(shutil.disk_usage(W).free / 1e9, 1)
    need_gb = sum(m[5] for m in MODELS) / 1e9 + 20
    if not a.model_dir and st["free_gb_start"] < need_gb:
        st["void"].append("free disk %.1f GB < %.0f GB" % (st["free_gb_start"], need_gb)); return done(3)
    mroot = a.model_dir or os.path.join(W, "m")
    ready = {}

    def dl():
        res = [fetch(HF % (repo, rev, f), os.path.join(mroot, sub, f), sha, size) for repo, rev, sub, f, sha, size in MODELS]
        log("models", [m for _, m in res])
        ready["ok"] = all(ok for ok, _ in res)
    th = None
    if a.model_dir:
        ready["ok"] = True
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
    total, free, devl = list_free(d)
    st["devices"] = devl
    log("devices", devl, "total", total, "free", free)
    if free is None or (not a.model_dir and not any("8060s" in x.lower() for x in devl)):
        st["void"].append("no Radeon 8060S Vulkan device (%s)" % devl); return done(3)
    src, cap_py = None, None
    if tc is not None:
        tc.join()
        cap_py, st["capture_torch"] = cap.get("r", (None, "-"))
        try:
            src = os.path.join(W, "unsloth")
            if not os.path.isdir(src):
                subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/unslothai/unsloth", src], check=True, timeout=1800)
            st["studio_commit"] = subprocess.run(["git", "-C", src, "log", "-1", "--format=%H %cI %s"], capture_output=True, text=True).stdout.strip()
        except Exception as ex:  # noqa: BLE001
            st["warn"].append("studio clone failed: %s" % ex); src = None
    while "ok" not in ready and th is not None and th.is_alive():
        time.sleep(10)
    if not ready.get("ok"):
        st["void"].append("model download failed"); return done(3)
    P = json.load(open(os.path.join(HERE, "prompts.json"), encoding="utf-8"))
    import qbench
    qbench.DEPTHS["d32k"] = 32000
    rf = open(os.path.join(OUT, "rows.jsonl"), "a", encoding="utf-8")
    # ---- Studio captures (natural size) + 12 GB plans
    plans = {}
    for g in GROUPS:
        mdir = os.path.join(mroot, g["model"])
        c = studio_capture(d, mdir, g, src, cap_py)
        total, free, _ = list_free(d)
        fit_target = max(256, free - g["budget_mib"])
        tail, env, note = plan12(g, mdir, c, fit_target)
        if a.vk_moe_cache:
            env["LLAMA_MOE_CACHE_AUTO_VULKAN"] = "1"; note.append("LLAMA_MOE_CACHE_AUTO_VULKAN=1 in every arm (not Studio's default)")
        plans[g["name"]] = (mdir, tail, env)
        st["groups"][g["name"]] = {"studio_capture": c, "free_mib": free, "total_mib": total, "budget_mib": g["budget_mib"],
                                   "fit_target": fit_target, "argv12": tail, "env12": env, "notes": note}
        st["warn"] += ["%s: %s" % (g["name"], n) for n in note]
        if c.get("source") != "studio":
            st["warn"].append("%s: Studio capture failed (%s); 12 GB plan used as is" % (g["name"], (c.get("error") or "")[:300]))
        log("studio argv %s (%s):" % (g["name"], c.get("source")), " ".join(c.get("tail") or []), "env", c.get("env_added"))
        log("12 GB plan %s: free %s budget %s fit-target %s:" % (g["name"], free, g["budget_mib"], fit_target), " ".join(tail), "env", env)
    json.dump(st, open(os.path.join(OUT, "r247_status.json"), "w", encoding="utf-8"), indent=1)
    # ---- matrix: 12 GB plans, A / LEND / A_aa rotated, 3 rounds
    per = None
    for rd in range(a.rounds):
        for g in GROUPS:
            mdir, tail, env = plans[g["name"]]
            order = ARMS[rd % len(ARMS):] + ARMS[:rd % len(ARMS)]
            R = dict(P["rounds"][rd % len(P["rounds"])])
            R["d32k"] = P["rounds"][(rd + 1) % len(P["rounds"])]["d16k"] + "\n\n" + R["d16k"]
            for arm in order:
                if per and time.time() + per * 1.3 > deadline:
                    st["not_run"].append("%s %s r%d (budget)" % (g["name"], arm, rd)); continue
                dt = launch(d, g["name"], tail, env, os.path.join(mdir, g["main"]), arm, rd, R, ["d0", "chat", "d32k"], rf)
                per = max(per or 0, dt)
    # ---- natural-size probe (Studio's own Vulkan argv): A_nat / LEND_nat, d0 + chat, 1 round
    for g in ([] if a.no_natural else GROUPS):
        c = st["groups"][g["name"]]["studio_capture"]
        if c.get("source") != "studio":
            st["not_run"].append("%s natural probe: no Studio capture" % g["name"]); continue
        mdir = os.path.join(mroot, g["model"])
        tail = list(c["tail"]) + ([] if DEV in " ".join(c["tail"]) else ["--device", DEV])
        R = dict(P["rounds"][0])
        for arm in ("A_nat", "LEND_nat"):
            if time.time() + (per or 300) * 1.3 > deadline:
                st["not_run"].append("%s %s (budget)" % (g["name"], arm)); continue
            launch(d, g["name"], tail, c.get("env_added") or {}, os.path.join(mdir, g["main"]), arm, 0, R, ["d0", "chat"], rf)
    rf.close()
    return done(0)


if __name__ == "__main__":
    sys.exit(main())
