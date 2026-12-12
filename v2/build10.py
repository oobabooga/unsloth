#!/usr/bin/env python3
"""Round 10 no-regression, gfx1151: build OLDS and NEW on the runner with identical cmake flags.

  build10.py --work W --backend rocm|vulkan|hip

OLDS = unslothai/llama.cpp release source llama.cpp-source-b13146-mix-b2e591c.tar.gz (round 9, sha256 checked).
NEW  = round 10 merged tree: v2/src/new.tar.xz = git archive of tree 5c52fe9d (ggml-org b13146 + new.diff.xz), sha256 checked;
       on Linux the extracted tree is also re-hashed with git write-tree and must equal NEWTREE.
Writes W/bins10.json {"OLDS": dir, "NEW": dir, ...} and W/out/build10.txt. HIP: /opt/rocm (Linux) or TheRock gfx1151 wheels + MSVC
env (Windows), as temp/hchip hc.py. Vulkan: LunarG SDK (as the vk1210 harness).
"""
import argparse, glob, hashlib, json, os, platform, shutil, subprocess, sys, tarfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = platform.system() == "Windows"
EXE = ".exe" if WIN else ""
OLDS_URL = "https://github.com/unslothai/llama.cpp/releases/download/b13146-mix-b2e591c/llama.cpp-source-b13146-mix-b2e591c.tar.gz"
OLDS_SHA = "5d52bd803181897725f57827593b4f49d93a8c6a01d458604cb0faeab4a83eed"
NEW_SHA = "7e0354648be6818290a63fa9f42742411239fbf14a50f630d346386a7ccbeda8"
NEWTREE = "5c52fe9d4d8a273efaf8ecf7dbfebdb0bfbf1415"
SDKVER = "1.4.363.1"
TARGETS = ["llama-server", "llama-bench", "llama-completion"]
LOGL = []


def log(s):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), s)
    print(s, flush=True); LOGL.append(s)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd, logf, cwd=None, env=None, timeout=None):
    with open(logf, "a", encoding="utf-8", errors="replace") as f:
        f.write("$ %s\n" % " ".join(cmd)); f.flush()
        try:
            return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            f.write("TIMEOUT\n"); return 124


def curl(url, dest):
    for _ in range(4):
        r = subprocess.run(["curl", "-fL", "--retry", "8", "--retry-delay", "10", "-sS", "-o", dest, url], capture_output=True, text=True)
        if r.returncode == 0:
            return True
        log("curl rc=%d %s" % (r.returncode, r.stderr[-200:]))
        time.sleep(10)
    return False


def vcvars(env):
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vc = os.path.join(pf86, "Microsoft Visual Studio", "2022", "BuildTools", "VC", "Auxiliary", "Build", "vcvars64.bat")
    vsw = os.path.join(pf86, "Microsoft Visual Studio", "Installer", "vswhere.exe")
    if os.path.exists(vsw):
        p = subprocess.run([vsw, "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
        if p and os.path.exists(os.path.join(p, "VC", "Auxiliary", "Build", "vcvars64.bat")):
            vc = os.path.join(p, "VC", "Auxiliary", "Build", "vcvars64.bat")
    log("vcvars " + vc)
    out = subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True, shell=True).stdout
    for l in out.splitlines():
        if "=" in l:
            k, v = l.split("=", 1); env[k] = v


def hip_env(W, OUT):
    env = dict(os.environ)
    if not WIN:
        R = "/opt/rocm"
        env.update({"HIPCXX": R + "/llvm/bin/clang", "HIP_PATH": R, "ROCM_PATH": R, "PATH": R + "/bin:" + env.get("PATH", "")})
        r = subprocess.run(["hipconfig", "--version"], capture_output=True, text=True, env=env)
        log("hipconfig %s" % (r.stdout.strip() or r.stderr.strip()))
        return env, ["-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DAMDGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF",
                     "-DCMAKE_HIP_COMPILER=" + R + "/llvm/bin/clang", "-DCMAKE_PREFIX_PATH=" + R, "-DBUILD_SHARED_LIBS=OFF",
                     "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", "-DCMAKE_EXE_LINKER_FLAGS=-no-pie"], {}
    V = os.path.join(W, "venv")
    t0 = time.time()
    subprocess.call([sys.executable, "-m", "venv", V])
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
    vcvars(env)
    ocml = glob.glob(os.path.join(R, "**", "ocml.bc"), recursive=True)
    if not ocml:
        log("FATAL no ocml.bc"); return None
    bc = os.path.dirname(ocml[0])
    env.update({"HIP_PATH": R, "ROCM_PATH": R, "HIP_PLATFORM": "amd", "HIP_DEVICE_LIB_PATH": bc,
                "PATH": os.path.join(R, "bin") + ";" + os.path.join(R, "lib", "llvm", "bin") + ";" + env.get("PATH", "")})
    hfl = "--rocm-path=%s --rocm-device-lib-path=%s -Wno-unused-command-line-argument" % (R.replace("\\", "/"), bc.replace("\\", "/"))
    extra = {"rocm_root": R}
    for name in ("rocblas", "hipblaslt"):
        libs = [p for p in glob.glob(os.path.join(R, "**", name, "library"), recursive=True) if os.path.isdir(p)]
        if libs:
            extra["_" + name] = libs[0]
    return env, ["-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DAMDGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF",
                 "-DCMAKE_C_COMPILER=" + clang, "-DCMAKE_CXX_COMPILER=" + clangxx, "-DCMAKE_HIP_COMPILER=" + clangxx,
                 "-DCMAKE_PREFIX_PATH=" + R, "-DROCM_DIR=" + R, "-DCMAKE_CXX_FLAGS=" + hfl, "-DCMAKE_HIP_FLAGS=" + hfl,
                 "-DBUILD_SHARED_LIBS=OFF"], extra


def vk_env(W, OUT):
    env = dict(os.environ)
    V = os.path.join(W, "vksdk")
    if WIN:
        inst = os.path.join(W, "vksdk.exe")
        if not os.path.exists(os.path.join(V, "Bin", "glslc.exe")):
            curl("https://sdk.lunarg.com/sdk/download/%s/windows/vulkansdk-windows-X64-%s.exe" % (SDKVER, SDKVER), inst)
            rc = run([inst, "--root", V, "--accept-licenses", "--default-answer", "--confirm-command", "install"],
                     os.path.join(OUT, "sdk_install.log"), timeout=1200)
            log("sdk install rc=%d" % rc)
        if not os.path.exists(os.path.join(V, "Bin", "glslc.exe")):
            log("FATAL no glslc in %s" % V); return None
        vcvars(env)
        env["VULKAN_SDK"] = V
        env["PATH"] = os.path.join(V, "Bin") + ";" + env.get("PATH", "")
        return env, ["-DGGML_VULKAN=ON", "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl"], {}
    if not os.path.exists(os.path.join(V, "x86_64", "bin", "glslc")):
        os.makedirs(V, exist_ok=True)
        curl("https://sdk.lunarg.com/sdk/download/%s/linux/vulkansdk-linux-x86_64-%s.tar.xz" % (SDKVER, SDKVER), os.path.join(W, "vksdk.tar.xz"))
        subprocess.call(["tar", "xJf", os.path.join(W, "vksdk.tar.xz"), "-C", V, "--strip-components=1"])
        if os.path.exists(os.path.join(W, "vksdk.tar.xz")):
            os.remove(os.path.join(W, "vksdk.tar.xz"))
    X = os.path.join(V, "x86_64")
    if not os.path.exists(os.path.join(X, "bin", "glslc")):
        log("FATAL no glslc"); return None
    env["VULKAN_SDK"] = X
    env["PATH"] = os.path.join(X, "bin") + ":" + env.get("PATH", "")
    return env, ["-DGGML_VULKAN=ON", "-DVulkan_LIBRARY=" + os.path.join(X, "lib", "VulkanLoader", "lib", "libvulkan.so"),
                 "-DVulkan_INCLUDE_DIR=" + os.path.join(X, "include"),
                 "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"], {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--backend", required=True)
    a = ap.parse_args()
    W = a.work; OUT = os.path.join(W, "out"); os.makedirs(OUT, exist_ok=True)
    srcs = {}
    # NEW
    p = os.path.join(HERE, "src", "new.tar.xz")
    h = sha256(p)
    log("new.tar.xz sha256 %s %s" % (h, "OK" if h == NEW_SHA else "MISMATCH"))
    if h != NEW_SHA:
        sys.exit(1)
    S = os.path.join(W, "src_NEW"); os.makedirs(S, exist_ok=True)
    with tarfile.open(p) as tf:
        tf.extractall(S)
    if not WIN:
        for c in (["init", "-q"], ["config", "core.autocrlf", "false"], ["add", "-A", "-f"]):
            subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        t = subprocess.run(["git", "-C", S, "write-tree"], capture_output=True, text=True).stdout.strip()
        log("NEW git write-tree %s %s" % (t, "== NEWTREE" if t == NEWTREE else "!= NEWTREE " + NEWTREE))
        shutil.rmtree(os.path.join(S, ".git"), ignore_errors=True)
        if t != NEWTREE:
            sys.exit(1)
    srcs["NEW"] = S
    # OLDS
    arc = os.path.join(W, "olds.tar.gz")
    if not curl(OLDS_URL, arc) or sha256(arc) != OLDS_SHA:
        log("FATAL OLDS source download / sha256"); sys.exit(1)
    log("OLDS source sha256 OK")
    S = os.path.join(W, "src_OLDS"); os.makedirs(S, exist_ok=True)
    with tarfile.open(arc) as tf:
        tf.extractall(S)
    os.remove(arc)
    ents = [e for e in os.listdir(S)]
    if len(ents) == 1 and os.path.isdir(os.path.join(S, ents[0])):
        S = os.path.join(S, ents[0])
    srcs["OLDS"] = S
    r = hip_env(W, OUT) if a.backend in ("rocm", "hip") else vk_env(W, OUT)
    if r is None:
        sys.exit(1)
    env, bflags, extra = r
    common = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=ON", "-DGGML_OPENMP=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
              "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=OFF"] + bflags
    log("cmake flags (both arms): " + " ".join(common))
    bins = {}
    for arm in ("NEW", "OLDS"):
        B = os.path.join(W, "build_" + arm)
        t = time.time()
        if run(["cmake", "-S", srcs[arm], "-B", B] + common, os.path.join(OUT, "cmake_%s.log" % arm), env=env):
            log("FATAL configure %s" % arm); continue
        if run(["cmake", "--build", B, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_%s.log" % arm), env=env):
            log("FATAL build %s" % arm); continue
        d = os.path.join(W, "bins10", arm)
        shutil.copytree(os.path.join(B, "bin"), d, dirs_exist_ok=True)
        if not WIN:
            for root, _, files in os.walk(B):
                for f in files:
                    if ".so" in f and not os.path.exists(os.path.join(d, f)):
                        shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
        elif extra.get("rocm_root"):
            for dll in glob.glob(os.path.join(extra["rocm_root"], "bin", "*.dll")):
                shutil.copy2(dll, d)
        log("built %s in %.0f s -> %s" % (arm, time.time() - t, d))
        bins[arm] = d
        shutil.rmtree(B, ignore_errors=True)
    for k in ("_rocblas", "_hipblaslt"):
        if extra.get(k):
            bins[k] = extra[k]
    json.dump(bins, open(os.path.join(W, "bins10.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(OUT, "build10.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
    sys.exit(0 if "NEW" in bins and "OLDS" in bins else 1)


if __name__ == "__main__":
    main()
