#!/usr/bin/env python3
"""Windows gfx1151 prep for the confirmation matrix: downloads Qwen4-35B-A3B UD-Q4_K_XL (anonymous, resumed until the size
matches) in background threads while it installs TheRock ROCm (gfx1151) and builds, all with the same flags (HIP, static, Release):
  P0 P1 P2  remote_tree.py trees from arms.json (public GitHub only; tree hash must MATCH)
  M0 M1 M2  unslothai/llama.cpp release source b12966-mix-e49c75f, + mixfix.diff, + hgfix_mix.diff
Writes <work>/bins.json, <work>/out/prep.txt, and the rocBLAS / hipBLASLt library paths into GITHUB_ENV.
usage: win_build.py --work DIR [--only P0,P1,...]"""
import argparse, concurrent.futures as cf, glob, json, os, shutil, subprocess, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
REV = "85a51187d937d87d799be9a10fa30732ee31432c"
HF = "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/%s/UD-Q4_K_XL/" % REV
FILES = [("Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 24719106144), ("Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", 11520258240)]
MIX = "https://github.com/unslothai/llama.cpp/releases/download/b12966-mix-e49c75f/llama.cpp-source-b12966-mix-e49c75f.tar.gz"
LOG = []


def log(s):
    s = "[%s] %s" % (time.strftime("%H:%M:%S"), s)
    print(s, flush=True); LOG.append(s)


def fetch(url, dest, want=None):
    t0 = time.time(); err = ""
    for attempt in range(12):
        have = os.path.getsize(dest) if os.path.exists(dest) else 0
        if want and have == want:
            break
        if want and have > want:
            os.remove(dest); have = 0
        req = urllib.request.Request(url, headers={"Range": "bytes=%d-" % have} if have else {})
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
    return "%s %s %d bytes %.0f s %s" % ("ok" if want is None or got == want else "FAILED", os.path.basename(dest), got, time.time() - t0, err)


def run(cmd, logf, cwd=None, env=None):
    with open(logf, "w", encoding="utf-8", errors="replace") as f:
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=cwd, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--only", default="P0,P1,P2,M0,M1,M2")
    ns = ap.parse_args()
    W = ns.work; OUT = os.path.join(W, "out"); M = os.path.join(W, "models")
    for d in (OUT, M, os.path.join(W, "bins"), os.path.join(W, "src")):
        os.makedirs(d, exist_ok=True)
    ex = cf.ThreadPoolExecutor(max_workers=3)
    dls = [ex.submit(fetch, HF + fn, os.path.join(M, fn), size) for fn, size in FILES]
    mixf = ex.submit(fetch, MIX, os.path.join(W, "mix_src.tgz"))
    PY = sys.executable
    t0 = time.time()
    rc = run([PY, "-m", "venv", os.path.join(W, "venv")], os.path.join(OUT, "venv.log"))
    VP = os.path.join(W, "venv", "Scripts", "python.exe")
    rc = run([VP, "-m", "pip", "install", "-q", "--index-url", "https://rocm.nightlies.amd.com/v2/gfx1151/", "rocm[libraries,devel]"],
             os.path.join(OUT, "therock_pip.log"))
    if rc:
        log("FATAL TheRock pip rc=%d" % rc); sys.exit(1)
    sdk = os.path.join(W, "venv", "Scripts", "rocm-sdk.exe")
    run([sdk, "init"], os.path.join(OUT, "therock_init.log"))
    ROCM = subprocess.run([sdk, "path", "--root"], capture_output=True, text=True).stdout.strip()
    vers = subprocess.run([VP, "-m", "pip", "list"], capture_output=True, text=True).stdout
    log("TheRock %.0f s root %s; %s" % (time.time() - t0, ROCM, " ".join(l.split()[0] + "=" + l.split()[1] for l in vers.splitlines() if l.startswith("rocm"))))
    clang = os.path.join(ROCM, "lib", "llvm", "bin", "clang.exe"); clangxx = os.path.join(ROCM, "lib", "llvm", "bin", "clang++.exe")
    if not os.path.exists(clang):
        log("FATAL no clang at " + clang); sys.exit(1)
    vc = os.path.join(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), "Microsoft Visual Studio", "2022", "BuildTools", "VC", "Auxiliary", "Build", "vcvars64.bat")
    envs = subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True).stdout
    env = dict(os.environ)
    for l in envs.splitlines():
        if "=" in l:
            k, v = l.split("=", 1); env[k] = v
    ocml = (glob.glob(os.path.join(ROCM, "**", "ocml.bc"), recursive=True) or [None])[0]
    if not ocml:
        log("FATAL no ocml.bc"); sys.exit(1)
    env.update({"HIP_PATH": ROCM, "ROCM_PATH": ROCM, "HIP_PLATFORM": "amd", "HIP_DEVICE_LIB_PATH": os.path.dirname(ocml),
                "PATH": os.path.join(ROCM, "bin") + ";" + os.path.join(ROCM, "lib", "llvm", "bin") + ";" + env.get("PATH", "")})
    hflags = "--rocm-path=%s --rocm-device-lib-path=%s -Wno-unused-command-line-argument" % (ROCM.replace("\\", "/"), os.path.dirname(ocml).replace("\\", "/"))
    cmake_flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_C_COMPILER=" + clang, "-DCMAKE_CXX_COMPILER=" + clangxx,
                   "-DCMAKE_HIP_COMPILER=" + clangxx, "-DCMAKE_PREFIX_PATH=" + ROCM, "-DROCM_DIR=" + ROCM, "-DCMAKE_CXX_FLAGS=" + hflags,
                   "-DCMAKE_HIP_FLAGS=" + hflags, "-DGGML_HIP=ON", "-DAMDGPU_TARGETS=gfx1151", "-DGPU_TARGETS=gfx1151",
                   "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DBUILD_SHARED_LIBS=OFF", "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_CURL=OFF",
                   "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF"]
    dlls = glob.glob(os.path.join(ROCM, "bin", "*.dll"))
    bins = {}
    only = set(ns.only.split(","))

    def build(name, src, bdir, configure=True):
        t = time.time()
        if configure and run(["cmake", "-S", src, "-B", bdir] + cmake_flags, os.path.join(OUT, "cmake_%s.log" % name), env=env):
            log("FATAL configure %s" % name); return False
        if run(["cmake", "--build", bdir, "--target", "llama-server", "-j", "32"], os.path.join(OUT, "build_%s.log" % name), env=env):
            log("FATAL build %s" % name); return False
        d = os.path.join(W, "bins", name)
        shutil.copytree(os.path.join(bdir, "bin"), d, dirs_exist_ok=True)
        for f in dlls:
            shutil.copy2(f, d)
        exe = os.path.join(d, "llama-server.exe")
        log("built %s in %.0f s, %d bytes" % (name, time.time() - t, os.path.getsize(exe)))
        bins[name] = d
        return True

    gitcache = None
    if "P2" in only:
        only.add("P3")    # P3 (#479 on P1) rides along with P2 so the workflow (fingerprinted by the queue) stays unchanged
    for arm in ("P0", "P1", "P2", "P3"):
        if arm not in only:
            continue
        dest = os.path.join(W, "src", arm)
        if gitcache and not os.path.exists(os.path.join(dest, ".git")):
            shutil.copytree(gitcache, os.path.join(dest, ".git"))
        r = subprocess.run([PY, os.path.join(HERE, "remote_tree.py"), os.path.join(HERE, "arms.json"), arm, dest], capture_output=True, text=True)
        open(os.path.join(OUT, "tree_%s.log" % arm), "w", encoding="utf-8").write(r.stdout + r.stderr)
        log("remote_tree %s rc=%d %s" % (arm, r.returncode, (r.stdout.strip().splitlines() or ["?"])[-1]))
        if r.returncode != 0:
            continue
        gitcache = gitcache or os.path.join(W, "src", "P0", ".git")
        build(arm, dest, os.path.join(W, "build", arm))
    if only & {"M0", "M1", "M2"}:
        log("mix source: " + mixf.result())
        ms = os.path.join(W, "src", "mix"); os.makedirs(ms, exist_ok=True)
        subprocess.call(["tar", "-xzf", os.path.join(W, "mix_src.tgz"), "-C", ms, "--strip-components=1"])
        subprocess.call(["git", "-C", ms, "init", "-q"]); subprocess.call(["git", "-C", ms, "config", "core.autocrlf", "false"])
        bd = os.path.join(W, "build", "mix")
        if build("M0", ms, bd):
            for name, patch, prev in (("M1", "mixfix.diff", None), ("M2", "hgfix_mix.diff", "mixfix.diff")):
                if prev:
                    subprocess.call(["git", "-C", ms, "apply", "-R", "--whitespace=nowarn", os.path.join(HERE, "src", prev)])
                if subprocess.call(["git", "-C", ms, "apply", "--whitespace=nowarn", os.path.join(HERE, "src", patch)]):
                    log("FATAL patch %s does not apply" % patch); continue
                log("applied %s" % patch)
                build(name, ms, bd, configure=False)
    rb = [p for p in glob.glob(os.path.join(ROCM, "**", "library"), recursive=True) if os.path.basename(os.path.dirname(p)) == "rocblas"]
    hl = [p for p in glob.glob(os.path.join(ROCM, "**", "library"), recursive=True) if os.path.basename(os.path.dirname(p)) == "hipblaslt"]
    ge = os.environ.get("GITHUB_ENV")
    if ge:
        with open(ge, "a", encoding="utf-8") as f:
            if rb:
                f.write("ROCBLAS_TENSILE_LIBPATH=%s\n" % rb[0])
            if hl:
                f.write("HIPBLASLT_TENSILE_LIBPATH=%s\n" % hl[0])
    log("rocblas %s hipblaslt %s" % (rb[:1], hl[:1]))
    for d in dls:
        log(d.result())
    ok = all(os.path.exists(os.path.join(M, fn)) and os.path.getsize(os.path.join(M, fn)) == size for fn, size in FILES)
    for n, d in bins.items():
        r = subprocess.run([os.path.join(d, "llama-server.exe"), "--list-devices"], capture_output=True, text=True, timeout=120, cwd=d)
        log("devices %s: %s" % (n, " | ".join(l.strip() for l in (r.stdout + r.stderr).splitlines() if "ROCm" in l)[:300]))
    json.dump(bins, open(os.path.join(W, "bins.json"), "w", encoding="utf-8"), indent=1)
    open(os.path.join(OUT, "prep.txt"), "w", encoding="utf-8").write("\n".join(LOG) + "\n")
    log("bins %s model ok %s" % (sorted(bins), ok))
    sys.exit(0 if ok and bins else 1)


if __name__ == "__main__":
    main()
