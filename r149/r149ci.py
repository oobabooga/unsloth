#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r149ci.py: o1 r149 AMD bundle 11, gfx1151 leg (AMD CI Linux ROCm + RADV, Windows 11 AMD Vulkan). QUEUE_VERIFY rows 180 + 175.

Source = public unslothai/llama.cpp release source b13171-mix-036ab38 (r14.2) + rel2src149.diff (= src149 df9e789: r14.2 src142
3a84ea6 + #742 + 138a + g15 16a/16b/16c + o1 148a + 149t op cases; 5 key files sha-checked). One binary per backend; arms differ
only in env (all unset = S):
  16a  GGML_HIP_MMVQ_MOE_UNROLL=4|8 (arms M4, M8)     HIP MoE verify mat-vec K unroll (RDNA2-4 incl. gfx1151)
       GGML_HIP_MMVQ_RDNA3_SHORT=1 (SH, M8SH)          RDNA3_0 / RDNA4 only by code: expected INERT on gfx1151 (eng pass decides)
  16c  GGML_HIP_FA_GQA_PAD=1 (FA)                      HIP WMMA FA, GQA 6 padded to ncols2 8 + 1-2 col promotion (F16 KV only);
                                                       tile -> MMA_F16 kernel change, not bit-exact -> KLD gate
  16b  GGML_VK_NVFP4_MMVQ=1 (NV)                       Vulkan NVFP4 x Q8_1 MMVQ (Inkling experts); not bit-exact -> KLD gate
  148a LLAMA_MTP_EXPERTS_DEVICE=3 (E3)                 control: gfx1151 UMA + Studio --fit off -> expected INERT, text == S
Cells (priority order 16c, 16a, 16b, 148a): q38 = Qwen3.8-27B UD-Q4_K_XL HIP (S FA S_aa; d0 d16k d64k), q4 = Qwen4-35B-A3B UD-Q4_K_XL
HIP Auto MTP (S M4 M8 SH M8SH S_aa; pp8k d0 d16k), ink = Inkling-2-Mini UD-Q4_K_XL Vulkan DSpark (S NV S_aa; pp8k d0 d16k + KLD),
e3 = Qwen4 control (S E3, 2 rounds). Windows: ink only (Vulkan, MSVC build).
Phases: build (HIP + Vulkan on Linux, Vulkan on Windows; models + ROCm-torch capture venv in threads) -> devices -> Studio plan-only
argv capture per cell (public unsloth main, studio_argv_real.py) -> ops (test-backend-ops per switch vs S on the touched ops) -> aa
(2 warm-ups + 3 S launches, d0 spread > 2% = BADHOST: timing skipped) -> eng (one launch per arm per cell: drops non-engaging arms)
-> kld (q38: S base, FA, S_aa at -c 16384 -ub 8, Studio KV type; ink: S base, NV, S_aa at -ub 4) -> matrices (3 rounds forward / reversed / interleaved, fresh
server per launch, same --threads, greedy md5) -> summ149ci.py.
  python -u r149ci.py --work DIR --os linux|windows [--cells q38,q4,ink,e3] [--rounds 3] [--budget-min 240] [--threads 8]
         dry run: --bins-hip D --bins-vk D --model-dir D --no-capture
Exit 0 = status written (out/r149_status.json, out/SUMMARY149.md, out/verdict149.json); 3 = VOID before any measurement.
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
DIFF, DIFF_SHA = "rel2src149.diff", "642a3a58fbe68e040066761bed9fdce5a01deccc8a62569c6f20af998599629d"
THEROCK_IDX = "https://repo.amd.com/rocm/whl/gfx1151/"
TORCH_IDX = ["https://repo.amd.com/rocm/whl/gfx1151/", "https://repo.amd.com/rocm/whl-multi-arch/"]
CAP_DEPS = ["fastapi", "pydantic", "structlog", "huggingface_hub>=1.32", "psutil", "gguf", "json5", "jinja2", "httpx", "packaging",
            "typer", "cryptography", "pyjwt", "python-multipart", "pyyaml", "requests", "sqlalchemy", "aiofiles", "uvicorn", "orjson"]
TARGETS = ["llama-server", "llama-perplexity", "test-backend-ops"]
HF = "https://huggingface.co/%s/resolve/%s/%s"
# (repo, revision, file, sha256 = LFS oid, bytes, local subdir); HF API 12-19, no weights pulled to pin them
MODELS = {
    "q38": [("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "Qwen3.8-27B-UD-Q4_K_XL.gguf",
             "2a5f3565f39cf885103da591182c1266da64745737b42b452fd3e675369f1211", 17659407264, "q38"),
            ("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "MTP/mtp-Qwen3.8-27B-Q4_0.gguf",
             "50d9ce5a6da381bbcfb31061cf73df94a90e6faf8efeddee379a9cb8f1501c6e", 1369590656, "q38"),
            ("unsloth/Qwen3.8-27B-GGUF", "4af51b3542f775b0a8e4b310bfb3f17e01c306c9", "mmproj-F16.gguf",
             "cbb841a9ee0636b2ec172f5bb8df2ea8dfeb01e90fe7c6126581d662a0b4e43e", 927607488, "q38")],
    "q4": [("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
            "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6", 24719106144, "q4"),
           ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf",
            "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240, "q4"),
           ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad", "mmproj-F16.gguf",
            "3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6", 899283200, "q4")],
    "ink": [("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
             "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736, "ink"),
            ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "dspark-Inkling-2-Mini-Q8_0.gguf",
             "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0", 503889952, "ink"),
            ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "dspark-Inkling-2-Mini-Q8_0_Old.gguf",
             "2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773", 402278560, "ink")],
}
MODELS["e3"] = MODELS["q4"]
E_MOE, E_SH, E_FA, E_NV, E_E3 = ("GGML_HIP_MMVQ_MOE_UNROLL", "GGML_HIP_MMVQ_RDNA3_SHORT", "GGML_HIP_FA_GQA_PAD", "GGML_VK_NVFP4_MMVQ",
                                 "LLAMA_MTP_EXPERTS_DEVICE")
ARM_ENV = {"S": {}, "S_aa": {}, "M4": {E_MOE: "4"}, "M8": {E_MOE: "8"}, "SH": {E_SH: "1"}, "M8SH": {E_MOE: "8", E_SH: "1"},
           "FA": {E_FA: "1"}, "NV": {E_NV: "1"}, "E3": {E_E3: "3"}}
# engagement line per switch (regex on the server log); an arm engages when every switch it sets printed its line
SW_LINE = {E_MOE: r"HIP MoE mat-vec K unroll engaged", E_SH: r"HIP RDNA short-row mat-vec engaged",
           E_FA: r"HIP RDNA WMMA padded-GQA FA engaged", E_NV: r"NVFP4 x Q8_1 integer-dot (mat-vec|MUL_MAT_ID) engaged",
           E_E3: r"MTP experts( first)?[ :(]"}
EXPECT_INERT = {E_SH: "RDNA3_SHORT acts on RDNA3_0 / RDNA4 only (gfx1151 is RDNA3.5)",
                E_E3: "148a acts in --fit only; Studio's gfx1151 argv is -ngl -1 --fit off on 128 GB UMA (nothing spills)"}
CELLS = {
    "q38": {"backend": "hip", "arms": ["S", "FA", "S_aa"], "scen": ["d0", "d16k", "d64k"], "target": ["d16k", "d64k"], "judge": "kld",
            "ops": [(E_FA, "1", "FLASH_ATTN_EXT", r"nr23=\[6,1\]")]},
    "q4": {"backend": "hip", "arms": ["S", "M4", "M8", "SH", "M8SH", "S_aa"], "scen": ["pp8k", "d0", "d16k"], "target": ["d0", "d16k"],
           "judge": "md5", "ops": [(E_MOE, "4", "MUL_MAT_ID", r"n_mats=8,n_used=4,b=0,m=64,"), (E_MOE, "8", "MUL_MAT_ID", r"n_mats=8,n_used=4,b=0,m=64,"),
                                   (E_MOE, "8", "MUL_MAT_ID", r"type_a=(q4_K|q5_K|q6_K|q8_0|mxfp4|nvfp4|iq4_xs),type_b=f32,n_mats=(4|8),"),
                                   (E_SH, "1", "MUL_MAT", r"m=(4|67|256),n=1,k=(704|2816),")]},
    "ink": {"backend": "vk", "arms": ["S", "NV", "S_aa"], "scen": ["pp8k", "d0", "d16k"], "target": ["d0", "d16k"], "judge": "kld",
            "ops": [(E_NV, "1", "MUL_MAT", r"nvfp4"), (E_NV, "1", "MUL_MAT_ID", r"nvfp4")]},
    "e3": {"backend": "hip", "arms": ["S", "E3"], "scen": ["d0"], "target": ["d0"], "judge": "md5", "rounds": 2, "control": True, "ops": []},
}
DEV = {"hip": "ROCm0", "vk": "Vulkan0"}
DROP = {"-m": 1, "--model": 1, "--port": 1, "--host": 1, "--alias": 1, "--slot-save-path": 1, "--api-key-file": 1, "--api-key": 1,
        "--video-ffmpeg-dir": 1, "--threads": 1, "-t": 1, "--metrics": 0}
# used only if the live Studio capture fails (verdict tag ARGV=fallback): i24596 sthip (Qwen4, 12-19), vks131 Inkling, Qwen3.8 guess
FALLBACK = {
    "q4": ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "1048576", "--ubatch-size", "1024", "-ngl", "-1", "--fit",
           "off", "--kv-unified", "--jinja", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--spec-draft-sampling", "probabilistic",
           "--reasoning", "on", "--chat-template-kwargs", '{"preserve_thinking": true}', "--mmproj", "@D:mmproj-F16.gguf", "--ctx-checkpoints", "25"],
    "q38": ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "262144", "-ngl", "-1", "--fit", "off", "--kv-unified", "--jinja",
            "--model-draft", "@D:mtp-Qwen3.8-27B-Q4_0.gguf", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3", "--reasoning", "on",
            "--mmproj", "@D:mmproj-F16.gguf"],
    "ink": ["--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "600064", "-ngl", "-1", "--fit", "off", "--jinja",
            "--model-draft", "@D:dspark-Inkling-2-Mini-Q8_0_Old.gguf", "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
            "--spec-draft-n-ubatch", "64", "--no-spec-draft-backend-sampling", "--chat-template-kwargs", '{"reasoning_effort": "high"}'],
}
FALLBACK["e3"] = FALLBACK["q4"]
PORT = int(os.environ.get("R149_PORT", "18749"))
T0 = time.time()
LOGL = []
OUT = None


def log(*a):
    s = "%s [%5.0fs] %s" % (time.strftime("%H:%M:%S"), time.time() - T0, " ".join(str(x) for x in a))
    print(s, flush=True)
    LOGL.append(s)


def fetch(url, dest, sha=None, size=None):
    """sha256-checked download; AMD_CI_CACHE_ROOT (per-machine cache from the preamble) as in the i24596 kit."""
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


def hip_env(W, st):
    """/opt/rocm when it has a HIP clang + hip cmake config, else TheRock pip rocm[libraries,devel] (gfx1151 index)."""
    env = dict(os.environ)
    cands = []
    if os.path.exists("/opt/rocm/lib/llvm/bin/clang++") and os.path.exists("/opt/rocm/lib/cmake/hip"):
        cands.append(("opt", "/opt/rocm", "/opt/rocm/lib/llvm/bin"))
    for kind, R, llvm in cands:
        st["rocm"] = {"kind": kind, "root": R}
        break
    else:
        vd = os.path.join(W, "venv_rocm"); py = os.path.join(vd, "bin", "python")
        if not os.path.exists(py):
            subprocess.run([sys.executable, "-m", "venv", vd], timeout=600)
        r = subprocess.run([py, "-m", "pip", "install", "-q", "--index-url", THEROCK_IDX, "rocm[libraries,devel]"], capture_output=True,
                           text=True, timeout=3000)
        open(os.path.join(OUT, "pip_rocm.log"), "w").write(r.stdout[-8000:] + r.stderr[-8000:])
        rs = os.path.join(vd, "bin", "rocm-sdk")
        subprocess.run([rs, "init"], capture_output=True, timeout=1200)
        R = subprocess.run([rs, "path", "--root"], capture_output=True, text=True).stdout.strip()
        if not R or not os.path.exists(os.path.join(R, "lib", "llvm", "bin", "clang++")):
            log("FATAL no HIP toolchain (opt/rocm: no clang or hip cmake; TheRock pip rc=%s)" % r.returncode); return None
        llvm = os.path.join(R, "lib", "llvm", "bin")
        st["rocm"] = {"kind": "therock-pip", "root": R, "version": subprocess.run([rs, "version"], capture_output=True, text=True).stdout.strip()}
    env.update(HIP_PATH=R, ROCM_PATH=R, HIP_PLATFORM="amd", PATH=os.path.join(R, "bin") + ":" + llvm + ":" + env.get("PATH", ""))
    for root, _, files in os.walk(R):
        if "ocml.bc" in files:
            env["HIP_DEVICE_LIB_PATH"] = root; break
    st["rocm"]["clang"] = subprocess.run([os.path.join(llvm, "clang"), "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    log("HIP toolchain", json.dumps(st["rocm"]))
    return env, ["-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DCMAKE_PREFIX_PATH=" + R,
                 "-DCMAKE_C_COMPILER=" + os.path.join(llvm, "clang"), "-DCMAKE_CXX_COMPILER=" + os.path.join(llvm, "clang++"),
                 "-DCMAKE_HIP_COMPILER=" + os.path.join(llvm, "clang++"), "-DBUILD_SHARED_LIBS=ON", "-DCMAKE_INSTALL_RPATH=$ORIGIN",
                 "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]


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
    for ln in open(os.path.join(HERE, "src149_keyfiles.sha256"), encoding="utf-8"):
        h, f = ln.split()
        if hashlib.sha256(open(os.path.join(S, f), "rb").read().replace(b"\r\n", b"\n")).hexdigest() != h:
            bad.append(f)
    if bad:
        st["void"].append("key files differ from src149 df9e789: %s" % bad); return None
    st["src149"] = "df9e789 (release %s + %s, key files ok)" % (TAG, DIFF)
    return S


def build(W, S, kind, st):
    r = hip_env(W, st) if kind == "hip" else vk_env(W)
    if r is None:
        st["void"].append("%s toolchain" % kind); return None
    env, extra = r
    Bd = os.path.join(W, "build_" + kind)
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF"] + extra
    if kind == "vk":
        flags.append("-DGGML_VULKAN=ON")
    t = time.time()
    if run(["cmake", "-S", S, "-B", Bd] + flags, os.path.join(OUT, "cmake_%s.log" % kind), env=env):
        st["void"].append("cmake %s failed" % kind); return None
    if run(["cmake", "--build", Bd, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_%s.log" % kind), env=env):
        st["void"].append("build %s failed (build_%s.log)" % (kind, kind)); return None
    d = os.path.join(W, "bins", kind)
    shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    if not WIN:
        for root, _, files in os.walk(Bd):
            for f in files:
                if ".so" in f and not os.path.exists(os.path.join(d, f)):
                    shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st.setdefault("build_s", {})[kind] = round(time.time() - t)
    log("built %s in %d s -> %s" % (kind, st["build_s"][kind], d))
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


def kv_types(tail):
    def val(*fl):
        for f in fl:
            if f in tail and tail.index(f) + 1 < len(tail):
                return tail[tail.index(f) + 1]
        return "f16 (default)"
    return {"k": val("--cache-type-k", "-ctk"), "v": val("--cache-type-v", "-ctv")}


def studio_capture(W, d, cell, mdir, st, src, cap_py):
    res = {"source": "fallback"}
    if src and cap_py:
        try:
            j = os.path.join(OUT, "sargv", "%s.json" % cell); os.makedirs(os.path.dirname(j), exist_ok=True)
            e = bin_env(d); e["PYTHONDONTWRITEBYTECODE"] = "1"
            mp = os.path.join(mdir, MODELS[cell][0][5], os.path.basename(MODELS[cell][0][2]))
            r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(src, "studio", "backend"),
                                "--fakebin", tool(d, "llama-server"), "--model", mp, "--ctx", "0", "--spec", "auto", "--label", cell,
                                "--out-json", j], capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
            open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
            if r.returncode == 0 and os.path.exists(j):
                rj = json.load(open(j, encoding="utf-8"))
                if rj.get("argv"):
                    res.update(source="studio", argv_full=rj["argv"], tail=clean(rj["argv"]),
                               env_added={k: v for k, v in (rj.get("env_added") or {}).items()
                                          if k.startswith(("GGML_", "HIP_", "HSA_", "ROC", "LLAMA_", "AMD_", "GPU_", "RADV_", "MESA_"))
                                          and k not in ARM_ENV_KEYS})
            if res["source"] != "studio":
                res["error"] = "rc=%s %s" % (r.returncode, (r.stdout + r.stderr)[-1500:])
        except Exception as ex:  # noqa: BLE001
            res["error"] = "%s: %s" % (type(ex).__name__, ex)
    else:
        res["error"] = "capture disabled"
    if res["source"] != "studio":
        sub = os.path.join(mdir, MODELS[cell][0][5])
        res["tail"] = [x.replace("@D:", sub + os.sep) for x in FALLBACK[cell]]
        st["warn"].append("ARGV=fallback for %s (%s)" % (cell, res.get("error", "?")[:300]))
    if DEV[CELLS[cell]["backend"]] not in " ".join(res["tail"]) and CELLS[cell]["backend"] == "vk":
        res["tail"] += ["--device", "Vulkan0"]
    res["kv"] = kv_types(res["tail"])
    st.setdefault("studio", {})[cell] = res
    log("studio argv %s (%s, KV %s):" % (cell, res["source"], res["kv"]), " ".join(res["tail"]))
    return res["tail"], res.get("env_added") or {}


ARM_ENV_KEYS = {k for v in ARM_ENV.values() for k in v}


# ------------------------------------------------------------------ ops
def parse_ops(txt):
    res = {}
    for m in re.finditer(r"^\s+([A-Z_0-9]+)\((.*)\): (OK|FAIL|not supported)", txt, re.M):
        res["%s(%s)" % (m.group(1), m.group(2))] = m.group(3)
    return res


def ops_phase(bins, cells, st):
    """test-backend-ops eval per (switch value, op, params filter) vs S on the same filter; S runs are shared (memo).
    Gate: ON ran > 0 cases, ON failures are a subset of S's, ON crashed only if S crashed too."""
    out, memo = {}, {}

    def one(kind, op, pf, extra, tag):
        f = os.path.join(OUT, "ops", "%s.txt" % tag); os.makedirs(os.path.dirname(f), exist_ok=True)
        rc = run([tool(bins[kind], "test-backend-ops"), "test", "-b", DEV[kind], "-o", op, "-p", pf], f,
                 env=bin_env(bins[kind], "S", extra), timeout=2400)
        p = parse_ops(open(f, encoding="utf-8", errors="replace").read())
        return {"rc": rc, "ok": sum(v == "OK" for v in p.values()), "fail": sorted(k for k, v in p.items() if v == "FAIL"),
                "unsupported": sum(v == "not supported" for v in p.values())}
    n = 0
    for cell in cells:
        for sw, val, op, pf in CELLS[cell]["ops"]:
            kind = CELLS[cell]["backend"]
            if kind not in bins:
                continue
            n += 1
            key = "%s=%s %s %s" % (sw, val, op, pf)
            if (kind, op, pf) not in memo:
                memo[(kind, op, pf)] = one(kind, op, pf, {}, "%s_%02d_%s_S" % (cell, n, op))
            r = {"S": dict(memo[(kind, op, pf)]), "ON": one(kind, op, pf, {sw: val}, "%s_%02d_%s_%s%s" % (cell, n, op, sw, val))}
            new = sorted(set(r["ON"]["fail"]) - set(r["S"]["fail"]))
            r["new_fail"] = new[:20]
            r["ok_gate"] = r["ON"]["ok"] > 0 and not new and (r["ON"]["rc"] == 0 or r["S"]["rc"] != 0)
            r["S"]["fail"] = r["S"]["fail"][:20]; r["ON"]["fail"] = r["ON"]["fail"][:20]
            out[key] = r
            log("ops", key, json.dumps({a: {k: v for k, v in r[a].items() if k != "fail"} for a in ("S", "ON")}), "new_fail", len(new))
    st["ops"] = out


# ------------------------------------------------------------------ server + scenarios
class Server:
    def __init__(self, d, mpath, tail, senv, arm, tag, threads, extra_env=None):
        self.lf = os.path.join(OUT, "srv", "srv_%s.log" % tag); os.makedirs(os.path.dirname(self.lf), exist_ok=True)
        vb = [] if ("--verbosity" in tail or "-lv" in tail) else ["--verbosity", "4"]
        self.cmd = [tool(d, "llama-server"), "-m", mpath] + tail + vb + ["--threads", str(threads), "--host", "127.0.0.1", "--port", str(PORT)]
        e = bin_env(d, arm, dict(senv, **(extra_env or {})))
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
            depth = {"d16k": 16384, "d64k": 65536}[sc]
            base = {"d16k": 200000, "d64k": 500000}[sc]
            p = tok_slice(w[(base + 40000 * rd) % max(1, len(w) - depth * 5):], depth) + "\n\nContinue the text above:"
            r = s.complete(p, 128)
            tm = r["timings"]
            row[sc] = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"), "prompt_n": tm.get("prompt_n"),
                       "pp_tps": tm.get("prompt_per_second"), "md5": md5(r["content"])}
    row["ident"] = {k: md5(s.complete(p, 64)["content"]) for k, p in IDENT.items()}
    return row


def engaged(lf):
    txt = open(lf, encoding="utf-8", errors="replace").read()
    return {sw: len(re.findall(pat, txt)) for sw, pat in SW_LINE.items()}, txt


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
    lines, txt = engaged(s.lf)
    row["eng"] = lines
    m = re.findall(r"n_threads\s*=\s*(\d+)", txt)
    row["n_threads"] = sorted(set(m))
    row["wall_s"] = round(time.time() - s.t0, 1)
    log("launch", tag, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "runs"})
                                   for k, v in row.items() if k not in ("ident",)})[:700])
    return row


KLD_CFG = {
    # ink (16b): -c 512 -ub 4 so MUL_MAT_ID runs the n=4 mat-vec (MMVQ) path NV changes (ub 512 = prompt GEMM, NV untested)
    "ink": {"arm": "NV", "sw": E_NV, "dev": "Vulkan0", "args": ["-c", "512", "-b", "512", "-ub", "4", "--chunks", "16"]},
    # q38 (16c): not bit-exact (stock RDNA runs the tile kernel at GQA 6 small batch, FA=1 the MMA_F16 <DKQ,DV,2,8> kernel).
    # -c 16384 with 8-token batches (perplexity accepts n_batch < n_ctx: num_batches = n_ctx / n_batch), 1 chunk: the scored
    # second half sits at n_kv 8192..16384, where the padded path (Q cols <= 8, n_kv >= 4096) engages. Studio's KV type.
    "q38": {"arm": "FA", "sw": E_FA, "dev": "ROCm0", "args": ["-c", "16384", "-b", "8", "-ub", "8", "--chunks", "1"]},
}


def kld_phase(W, d, mpath, st, cell, kv=None):
    cfg = KLD_CFG[cell]
    base_f = os.path.join(W, "kld_base_%s.bin" % cell)
    common = ["-m", mpath, "-ngl", "99", "-fa", "on", "-dev", cfg["dev"], "-f", os.path.join(HERE, "wiki.test.raw")] + cfg["args"]
    for flag, key in (("-ctk", "k"), ("-ctv", "v")):
        t = (kv or {}).get(key, "")
        if t and "default" not in t:
            common += [flag, t]
    res = {"args": common[2:], "base_rc": run([tool(d, "llama-perplexity")] + common + ["--kl-divergence-base", base_f],
                                               os.path.join(OUT, "kld_%s_S_base.log" % cell), env=bin_env(d, "S"), timeout=3600)}
    if res["base_rc"] == 0:
        for arm in (cfg["arm"], "S_aa"):
            lf = os.path.join(OUT, "kld_%s_%s.log" % (cell, arm))
            res[arm + "_rc"] = run([tool(d, "llama-perplexity")] + common + ["--kl-divergence-base", base_f, "--kl-divergence"], lf,
                                   env=bin_env(d, arm), timeout=3600)
            txt = open(lf, encoding="utf-8", errors="replace").read()
            mk = re.search(r"^Mean\s+KLD:\s+([-0-9.e]+)", txt, re.M)
            tp = re.search(r"^Same top p:\s+([-0-9.e]+)", txt, re.M)
            res[arm] = {"mean_kld": float(mk.group(1)) if mk else None, "same_top_p": float(tp.group(1)) if tp else None,
                        "engaged": len(re.findall(SW_LINE[cfg["sw"]], txt))}
    try:
        os.remove(base_f)
    except OSError:
        pass
    st.setdefault("kld", {})[cell] = res
    log("kld", cell, json.dumps(res))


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
    ap.add_argument("--cells", default=None, help="default linux q38,q4,ink,e3; windows ink")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=240)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bins-hip", default=None); ap.add_argument("--bins-vk", default=None)
    ap.add_argument("--model-dir", default=None, help="dry run: staged models (skips download + device gate)")
    ap.add_argument("--no-capture", action="store_true", help="dry run: fallback argv")
    ap.add_argument("--studio-src", default=None)
    a = ap.parse_args()
    W = os.path.abspath(a.work); OUT = os.path.join(W, "out")
    for sub in ("out", "dl", "m", "bins"):
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    cells = (a.cells or ("ink" if a.os == "windows" else "q38,q4,ink,e3")).split(",")
    deadline = T0 + a.budget_min * 60
    st = {"tag": TAG, "os": a.os, "cells": cells, "threads": a.threads, "rounds": a.rounds, "void": [], "warn": [], "not_run": [],
          "models": {c: ["%s@%s/%s" % (m[0], m[1], m[2]) for m in MODELS[c]] for c in cells}, "rows": {}, "eng": {}}

    def done(rc):
        st["elapsed_s"] = round(time.time() - T0)
        json.dump(st, open(os.path.join(OUT, "r149_status.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(OUT, "r149_log.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "summ149ci.py"), OUT], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        log("summ149ci rc=%d" % r.returncode, (r.stdout + r.stderr)[-2500:])
        return rc

    st["free_gb_start"] = round(shutil.disk_usage(W).free / 1e9, 1)
    need_gb = sum(m[4] for c in set(cells) for m in MODELS[c] if c != "e3") / 1e9 + 25
    if not a.model_dir and st["free_gb_start"] < need_gb:
        st["void"].append("free disk %.1f GB < %.0f GB" % (st["free_gb_start"], need_gb)); return done(3)
    mdir = a.model_dir or os.path.join(W, "m")
    ready = {}

    def dl():   # priority order of the cells; each cell's files flip ready[cell] when all sha-checked
        seen = set()
        for c in cells:
            res = []
            for repo, rev, f, sha, size, sub in MODELS[c]:
                dest = os.path.join(mdir, sub, os.path.basename(f))   # flat: shards, mmproj and sidecars next to the model
                if dest in seen:
                    continue
                seen.add(dest)
                res.append(fetch(HF % (repo, rev, f), dest, sha, size))
                if "/" in f and not f.startswith("UD-"):   # MTP/ sidecar: also at the repo-relative path Studio may probe
                    rel = os.path.join(mdir, sub, f)
                    if not os.path.exists(rel) and os.path.exists(dest):
                        os.makedirs(os.path.dirname(rel), exist_ok=True)
                        try:
                            os.link(dest, rel)
                        except OSError:
                            shutil.copyfile(dest, rel)
            log("models", c, [m for _, m in res])
            ready[c] = all(ok for ok, _ in res)
            if c == "q4":
                ready["e3"] = ready[c]
    th = None
    if a.model_dir:
        for c in cells:
            ready[c] = True
    else:
        th = threading.Thread(target=dl, daemon=True); th.start()
    cap = {}
    tc = None
    if not a.no_capture:
        tc = threading.Thread(target=lambda: cap.update(r=capture_python(W)), daemon=True); tc.start()
    kinds = sorted({CELLS[c]["backend"] for c in cells})
    bins = {}
    if a.bins_hip:
        bins["hip"] = a.bins_hip
    if a.bins_vk:
        bins["vk"] = a.bins_vk
    if any(k not in bins for k in kinds):
        S = prepare_source(W, st)
        if S is None:
            return done(3)
        for k in kinds:
            if k not in bins:
                d = build(W, S, k, st)
                if d is not None:
                    bins[k] = d
    for k in kinds:
        if k not in bins:
            st["warn"].append("backend %s not built: its cells are NOT_RUN" % k); continue
        r = subprocess.run([tool(bins[k], "llama-server"), "--list-devices"], capture_output=True, text=True, env=bin_env(bins[k]),
                           timeout=300, encoding="utf-8", errors="replace")
        devl = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if DEV[k] in ln]
        st.setdefault("devices", {})[k] = devl
        log("devices", k, devl)
        if not devl or (not a.model_dir and not any(("8060s" in x.lower() or "gfx1151" in x.lower()) for x in devl)):
            st["warn"].append("%s: no Radeon 8060S device (%s): its cells are NOT_RUN" % (k, devl)); bins.pop(k)
    cells = [c for c in cells if CELLS[c]["backend"] in bins] or []
    if not cells:
        st["void"].append("no backend built / no gfx1151 device"); return done(3)
    ops_phase(bins, cells, st)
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

    def wait_ready(c):
        while c not in ready and th is not None and th.is_alive():
            time.sleep(10)
        return ready.get(c, False)

    tails = {}
    for c in cells:
        if not wait_ready(c):
            st["not_run"].append("%s: model download failed" % c); continue
        mp = os.path.join(mdir, MODELS[c][0][5], os.path.basename(MODELS[c][0][2]))
        tails[c] = (mp,) + studio_capture(W, bins[CELLS[c]["backend"]], c, mdir, st, src, cap_py)
    # ---- A/A probe (first timed cell): 2 warm-ups + 3 S launches, d0 spread
    probe = next((c for c in cells if c in tails and c != "e3"), None)
    badhost = False
    if probe:
        mp, tail, senv = tails[probe]; d = bins[CELLS[probe]["backend"]]
        for i in range(2):
            launch(d, mp, tail, senv, "S", "aa_warm%d" % i, a.threads, ["d0"], 0)
        aa = [launch(d, mp, tail, senv, "S", "aa%d" % i, a.threads, ["d0"], i) for i in range(3)]
        v = [r["d0"]["tps"] for r in aa if r.get("d0", {}).get("tps")]
        spread = (max(v) - min(v)) / stt.median(v) * 100 if len(v) == 3 else None
        st["aa"] = {"cell": probe, "d0_tps": v, "spread_pct": spread, "md5": sorted({r.get("d0", {}).get("md5") for r in aa})}
        badhost = spread is None or spread > 2.0
        log("A/A probe", json.dumps(st["aa"]), "BADHOST" if badhost else "ok")
    st["badhost"] = badhost
    # ---- KLD for 16b (correctness: runs on a BADHOST too)
    for c in ("q38", "ink"):   # 16c then 16b (correctness: runs on a BADHOST too)
        if c in tails:
            kld_phase(W, bins[CELLS[c]["backend"]], tails[c][0], st, c, (st.get("studio") or {}).get(c, {}).get("kv"))
    if badhost:
        st["not_run"].append("timing matrices: BADHOST (A/A d0 spread > 2%)")
        return done(0)
    # ---- engagement pass + matrices, cell by cell in priority order
    for c in cells:
        if c not in tails:
            continue
        mp, tail, senv = tails[c]; d = bins[CELLS[c]["backend"]]; cfg = CELLS[c]
        arms = list(cfg["arms"])
        if time.time() + 15 * 60 > deadline:
            st["not_run"].append("%s: whole cell (budget)" % c); continue
        eng_scen = ["d16k"] if c == "q38" else ["d0"]
        st["eng"][c] = {}
        t_eng = time.time()
        for arm in arms:
            if arm == "S_aa":
                continue
            r = launch(d, mp, tail, senv, arm, "%s_eng_%s" % (c, arm), a.threads, eng_scen, 0)
            st["eng"][c][arm] = {"lines": r["eng"], "error": r.get("error"), "md5": r.get(eng_scen[0], {}).get("md5"),
                                 "ident": r.get("ident")}
        per_launch = (time.time() - t_eng) / max(1, len(arms) - 1)
        keep = []
        for arm in arms:
            sws = list(ARM_ENV[arm])
            if not sws or cfg.get("control"):
                keep.append(arm); continue
            e = st["eng"][c].get(arm, {})
            if all(e.get("lines", {}).get(sw, 0) > 0 for sw in sws):
                keep.append(arm)
            else:
                st["warn"].append("%s %s: no engagement line in the eng pass -> left out of the matrix" % (c, arm))
        st["eng"][c]["matrix_arms"] = keep
        rounds = cfg.get("rounds", a.rounds)
        rows = []
        est = None
        for rd in range(rounds):
            t_r = time.time()
            need = (est or per_launch * len(keep) * (5 if c == "q38" else 2))
            scen = cfg["scen"]
            if time.time() + need > deadline:
                if c == "q38" and rd >= 2 and time.time() + 0.45 * need <= deadline:   # d64k prefill is ~2/3 of a q38 round
                    scen = [x for x in scen if x != "d64k"]
                    st["not_run"].append("q38: d64k in round %d (budget; d64k has %d rounds)" % (rd, rd))
                else:
                    st["not_run"].append("%s: rounds %d..%d (budget)" % (c, rd, rounds - 1)); break
            for arm in orders(keep, rd):
                rows.append(launch(d, mp, tail, senv, arm, "%s_%s_r%d" % (c, arm, rd), a.threads, scen, rd))
            est = time.time() - t_r
        st["rows"][c] = rows
        json.dump(st, open(os.path.join(OUT, "r149_status.json"), "w", encoding="utf-8"), indent=1)
    return done(0)


if __name__ == "__main__":
    sys.exit(main())
