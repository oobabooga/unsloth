#!/usr/bin/env python3
"""build_vk.py (fleet3 AMD phase 3): Vulkan build of a source tarball (wt_final2 + 29-vk-iq3-xxs-mmq), Linux or Windows, no GPU needed.
LunarG SDK 1.4.363.1 (glslc) under the work dir, release-like flags, targets llama-server / test-backend-ops / llama-perplexity.
Linux: shared libs, RPATH $ORIGIN, packed to ART (a .tar.gz). Windows: static exes (cl + Ninja from vcvars), copied to ART (a folder).

  python build_vk.py --work W --src TARBALL --sha SHA256 --art OUT
"""
import argparse, hashlib, os, shutil, subprocess, sys, tarfile, time, urllib.request

WIN = os.name == "nt"
SDKVER = "1.4.363.1"
TARGETS = ["llama-server", "test-backend-ops", "llama-perplexity"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(cmd, out, env=None, timeout=5400):
    with open(out, "w", encoding="utf-8", errors="replace") as f:
        try:
            return subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return 124


def fetch(url, dest):
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0", "Accept": "*/*"})  # LunarG answers 403 to urllib's default agent
            with urllib.request.urlopen(req, timeout=600) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            return True
        except Exception as e:  # noqa: BLE001
            log("fetch retry", i, url, e); time.sleep(10)
    if shutil.which("curl"):
        return subprocess.call(["curl", "-fL", "--retry", "5", "-sS", url, "-o", dest]) == 0
    return False


def vk_env(W, I):
    env = dict(os.environ)
    V = os.path.join(W, "vksdk")
    if WIN:
        inst = os.path.join(W, "vksdk.exe")
        if not os.path.exists(os.path.join(V, "Bin", "glslc.exe")):
            fetch("https://sdk.lunarg.com/sdk/download/%s/windows/vulkansdk-windows-X64-%s.exe" % (SDKVER, SDKVER), inst)
            rc = run([inst, "--root", V, "--accept-licenses", "--default-answer", "--confirm-command", "install"], os.path.join(I, "sdk_install.log"), timeout=1200)
            log("sdk install rc", rc)
        if not os.path.exists(os.path.join(V, "Bin", "glslc.exe")):
            log("FATAL no glslc in", V); return None
        pf = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        vc = os.path.join(pf, "Microsoft Visual Studio", "2022", "BuildTools", "VC", "Auxiliary", "Build", "vcvars64.bat")
        vsw = os.path.join(pf, "Microsoft Visual Studio", "Installer", "vswhere.exe")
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
        if not shutil.which("ninja", path=env["PATH"]) or not shutil.which("cmake", path=env["PATH"]):
            venv = os.path.join(W, "bvenv_vk")
            subprocess.call([sys.executable, "-m", "venv", venv])
            subprocess.call([os.path.join(venv, "Scripts", "python.exe"), "-m", "pip", "-q", "install", "cmake", "ninja"])
            env["PATH"] = os.path.join(venv, "Scripts") + ";" + env["PATH"]
        log("cmake", shutil.which("cmake", path=env["PATH"]), "ninja", shutil.which("ninja", path=env["PATH"]))
        return env, ["-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl", "-DBUILD_SHARED_LIBS=OFF"]
    X = os.path.join(V, "x86_64")
    if not os.path.exists(os.path.join(X, "bin", "glslc")):
        os.makedirs(V, exist_ok=True)
        t = os.path.join(W, "vksdk.tar.xz")
        fetch("https://sdk.lunarg.com/sdk/download/%s/linux/vulkansdk-linux-x86_64-%s.tar.xz" % (SDKVER, SDKVER), t)
        subprocess.call(["tar", "xJf", t, "-C", V, "--strip-components=1"])
        if os.path.exists(t):
            os.remove(t)
    if not os.path.exists(os.path.join(X, "bin", "glslc")):
        log("FATAL no glslc"); return None
    venv = os.path.join(W, "bvenv_vk")  # cmake / ninja without root
    if not shutil.which("ninja") or not shutil.which("cmake"):
        subprocess.call([sys.executable, "-m", "venv", venv])
        subprocess.call([os.path.join(venv, "bin", "pip"), "-q", "install", "cmake", "ninja"])
        env["PATH"] = os.path.join(venv, "bin") + ":" + env.get("PATH", "")
    env["VULKAN_SDK"] = X
    env["PATH"] = os.path.join(X, "bin") + ":" + env.get("PATH", "")
    return env, ["-DVulkan_LIBRARY=" + os.path.join(X, "lib", "VulkanLoader", "lib", "libvulkan.so"), "-DVulkan_INCLUDE_DIR=" + os.path.join(X, "include"),
                 "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--src", required=True); ap.add_argument("--sha", required=True); ap.add_argument("--art", required=True)
    a = ap.parse_args()
    W = os.path.abspath(a.work); I = os.path.join(W, "art", "info_vk"); os.makedirs(I, exist_ok=True)
    t0 = time.time()
    h = hashlib.sha256(open(a.src, "rb").read()).hexdigest()
    open(os.path.join(I, "src_sha.txt"), "w").write("%s  %s\n" % (h, a.src)); log("src sha256", h)
    if h != a.sha:
        log("FATAL source tarball sha"); sys.exit(1)
    r = vk_env(W, I)
    if r is None:
        sys.exit(1)
    env, extra = r
    env["CCACHE_DISABLE"] = "1"
    S = os.path.join(W, "src_vk"); B = os.path.join(S, "build")
    shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(a.src) as tf:
        tf.extractall(S)
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_RPC=OFF", "-DGGML_CCACHE=OFF"] + extra
    cm = shutil.which("cmake", path=env["PATH"]) or "cmake"
    if run([cm, "-S", S, "-B", B] + flags, os.path.join(I, "cmake.log"), env):
        log("FATAL configure"); print(open(os.path.join(I, "cmake.log"), errors="replace").read()[-4000:]); sys.exit(2)
    tb = time.time()
    rc = run([cm, "--build", B, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(I, "build.log"), env)
    log("build rc", rc, "in %.0f s" % (time.time() - tb))
    bl = open(os.path.join(I, "build.log"), errors="replace").read()
    if rc:
        print("\n".join(ln for ln in bl.splitlines() if "error" in ln.lower() or "FAILED" in ln)[:6000])
    bd = os.path.join(B, "bin")
    ex = ".exe" if WIN else ""
    if not os.path.exists(os.path.join(bd, "llama-server" + ex)):
        log("FATAL no llama-server"); sys.exit(3)
    P = os.path.join(W, "pack_vk"); shutil.rmtree(P, ignore_errors=True); os.makedirs(P)
    for f in os.listdir(bd):
        if (f.split(".")[0] in TARGETS) or f.endswith(".dll") or ".so" in f:
            shutil.copy2(os.path.join(bd, f), P, follow_symlinks=True)
    if not WIN:
        for root, _, fs in os.walk(B):
            for f in fs:
                if ".so" in f and not os.path.exists(os.path.join(P, f)):
                    shutil.copy2(os.path.join(root, f), P, follow_symlinks=True)
    open(os.path.join(I, "pack_ls.txt"), "w").write("\n".join(sorted(os.listdir(P))) + "\n")
    if WIN:
        shutil.rmtree(a.art, ignore_errors=True); shutil.copytree(P, a.art)
    else:
        os.makedirs(os.path.dirname(a.art), exist_ok=True)
        with tarfile.open(a.art, "w:gz") as t:
            for f in sorted(os.listdir(P)):
                t.add(os.path.join(P, f), arcname=f)
    v = subprocess.run([os.path.join(P, "llama-server" + ex), "--version"], capture_output=True, text=True, timeout=120,
                       env=dict(env, LD_LIBRARY_PATH=P + os.pathsep + env.get("LD_LIBRARY_PATH", "")))
    open(os.path.join(I, "version.txt"), "w").write(v.stdout + v.stderr); log((v.stdout + v.stderr)[-400:])
    log("=== VK BUILD DONE rc=%s total %.0f s ===" % (rc, time.time() - t0))
    sys.exit(0 if os.path.exists(os.path.join(P, "test-backend-ops" + ex)) and os.path.exists(os.path.join(P, "llama-perplexity" + ex)) else 4)


if __name__ == "__main__":
    main()
