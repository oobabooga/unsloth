#!/usr/bin/env python3
"""Item C (sd.cpp fork ggml-patch 0083, Vulkan soft_max_large2/3 max reduction): build the Studio-pinned fork commit
(b8ee94c, Studio pin master-982-0518b34-ub8ee94c) with its ggml patch series, then the same tree + 0083, in ONE build
dir with ONE toolchain on this runner. Targets: sd-cli, sd-server (Studio's engine, for the E x C render) and
softmax_probe (ggml_soft_max Vulkan vs CPU on crafted > 16384-column rows). Writes --out JSON; binaries to
<work>/sdcpp_base and <work>/sdcpp_head. Toolchain code from amd_ci probes/vkvc (cmake + ninja via pip, LunarG SDK
copy_only on Windows / tarball on Linux, MSVC via vswhere else w64devkit). No token is read or sent.
usage: sdcpp_c_build.py --work DIR --out JSON --patch0083 FILE --probe-src FILE [--backend vulkan|cpu]"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

FORK = "https://github.com/unslothai/stable-diffusion.cpp.git"
FORK_SHA = "b8ee94caafb9e0d503119d5351a336bc76efb896"
PIN_TAG = "master-982-0518b34-ub8ee94c"
VK_VER = "1.4.363.1"
W64DEVKIT = "https://github.com/skeeto/w64devkit/releases/download/v2.11.0/w64devkit-x64-2.11.0.7z.exe"
SECRET = ("TOKEN", "API_KEY", "HF_AUTH", "SECRET", "PASSWORD")
WIN = os.name == "nt"
T0 = time.time()


def say(msg: str) -> None:
    print(f"[c-build {time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:.1f}m] {msg}", flush = True)


def clean_env(extra: dict | None = None, base: dict | None = None) -> dict:
    env = {k: v for k, v in (base or os.environ).items() if not any(s in k.upper() for s in SECRET)}
    env.update(extra or {})
    return env


def sh(cmd, timeout = 900, cwd = None, env = None, log: Path | None = None, tail = 2500) -> dict:
    t0 = time.time()
    rec = {"cmd": " ".join(map(str, cmd))[:300]}
    try:
        p = subprocess.run([str(c) for c in cmd], capture_output = True, text = True, errors = "replace",
                           timeout = timeout, cwd = cwd, env = env or clean_env())
        out = p.stdout + p.stderr
        rec.update(rc = p.returncode, out = out[-tail:])
    except subprocess.TimeoutExpired as e:
        out = str(e.stdout or "")
        rec.update(rc = "timeout", out = out[-tail:])
    except OSError as e:
        out = str(e)
        rec.update(rc = "missing", out = out)
    rec["s"] = round(time.time() - t0, 1)
    if log:
        with open(log, "a", encoding = "utf-8", errors = "replace") as fh:
            fh.write(f"\n$ {rec['cmd']}\n{out}\n[rc={rec['rc']}]\n")
    return rec


def sha(p: Path, algo = "sha256") -> str:
    h = hashlib.new(algo)
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, log: Path) -> dict:
    dest.parent.mkdir(parents = True, exist_ok = True)
    if dest.is_file() and dest.stat().st_size > 0:
        return {"cached": True, "bytes": dest.stat().st_size}
    rcs = []
    for _ in range(3):  # anonymous only: no auth header
        r = sh(["curl.exe" if WIN else "curl", "-sS", "--fail", "-L", "--retry", "5", "--retry-delay", "5",
                "-o", str(dest) + ".part", url], timeout = 5400, log = log)
        rcs.append(r["rc"])
        if r["rc"] == 0:
            os.replace(str(dest) + ".part", dest)
            return {"url": url, "bytes": dest.stat().st_size, "s": r["s"]}
        time.sleep(10)
    return {"url": url, "error": f"curl rc={rcs}"}


def msvc_env() -> dict | None:
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Microsoft Visual Studio" / \
        "Installer" / "vswhere.exe"
    if not vswhere.is_file():
        return None
    r = sh([vswhere, "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property", "installationPath"], timeout = 60)
    inst = r["out"].strip().splitlines()[0].strip() if r["rc"] == 0 and r["out"].strip() else ""
    bat = Path(inst) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat" if inst else None
    if not bat or not bat.is_file():
        return None
    r = sh(["cmd", "/c", f'call "{bat}" >nul 2>&1 && set'], timeout = 120, tail = 10**6)
    env = dict(ln.split("=", 1) for ln in r["out"].splitlines() if "=" in ln and not ln.startswith("="))
    return env if r["rc"] == 0 and shutil.which("cl", path = env.get("Path") or env.get("PATH")) else None


def toolchain(a, work: Path, log: Path) -> tuple[dict, dict | None]:
    tc: dict = {"which": {t: shutil.which(t) for t in ("git", "curl", "cmake", "ninja", "c++", "cl", "glslc", "nvcc", "ccache")}}
    env = clean_env()
    sep = os.pathsep
    tools = work / "pytools"
    if not (tools / "cmake" / "data" / "bin").is_dir():
        tc["pip"] = sh([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "--target", tools,
                        "cmake>=3.28", "ninja"], timeout = 900, log = log)
    tool_bin = [str(tools / m / "data" / "bin") for m in ("cmake", "ninja")] + [str(tools / "bin"), str(tools / "Scripts")]
    missing = []
    if a.backend == "cuda":
        nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").is_file() else None)
        tc["nvcc"] = nvcc
        if not nvcc:
            missing.append("nvcc")
        else:
            tool_bin.append(str(Path(nvcc).parent))
            tc["nvcc_version"] = sh([nvcc, "--version"], timeout = 60)["out"].strip().splitlines()[-1:]
        r = sh(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"], timeout = 60)
        tc["gpu"] = r["out"].strip()
        try:
            tc["cuda_arch"] = r["out"].strip().splitlines()[0].split(",")[1].strip().replace(".", "")
        except Exception:  # noqa: BLE001
            missing.append("compute capability")
        bin_dir = None
    elif a.backend == "cpu":
        bin_dir = None
    else:
        sdk_root = work / "vulkan_sdk"
        if WIN:
            exe = work / "dl" / "vulkan_sdk.exe"
            if not (sdk_root / "Bin" / "glslc.exe").is_file():
                tc["sdk_fetch"] = fetch(f"https://sdk.lunarg.com/sdk/download/{VK_VER}/windows/vulkan_sdk.exe", exe, log)
                tc["sdk_install"] = sh([exe, "--root", sdk_root, "--accept-licenses", "--default-answer",
                                        "--confirm-command", "install", "copy_only=1"], timeout = 1800, log = log)
            sdk = sdk_root
            glslc = sdk / "Bin" / "glslc.exe"
            bin_dir = sdk / "Bin"
        else:
            arc = work / "dl" / "vulkan_sdk.tar.xz"
            if not list(sdk_root.glob("*/x86_64/bin/glslc")):
                tc["sdk_fetch"] = fetch(f"https://sdk.lunarg.com/sdk/download/{VK_VER}/linux/vulkan_sdk.tar.xz", arc, log)
                if arc.is_file():
                    sdk_root.mkdir(parents = True, exist_ok = True)
                    tc["sdk_untar"] = sh(["tar", "-xJf", arc, "-C", sdk_root], timeout = 1800, log = log)
                    arc.unlink(missing_ok = True)
            c = sorted(sdk_root.glob("*/x86_64/bin/glslc"))
            sdk = c[0].parent.parent if c else sdk_root / VK_VER / "x86_64"
            glslc = sdk / "bin" / "glslc"
            sysvk = [p for p in ("/usr/lib/x86_64-linux-gnu/libvulkan.so.1", "/usr/lib64/libvulkan.so.1") if Path(p).is_file()]
            libs = sysvk + [str(p) for p in sorted(sdk.rglob("libvulkan.so*"))]
            tc["vulkan_library"] = libs[0] if libs else None
            bin_dir = sdk / "bin"
        tc["sdk"], tc["glslc"] = str(sdk), glslc.is_file()
        if not glslc.is_file():
            missing.append(f"Vulkan SDK glslc ({glslc})")
        env["VULKAN_SDK"] = str(sdk)
    if WIN:
        ms = msvc_env()
        if ms:
            env.update(clean_env(base = ms))
            tc["compiler"] = "msvc"
        else:
            dk = work / "w64devkit"
            if not (dk / "bin" / "g++.exe").is_file():
                sfx = work / "dl" / "w64devkit.7z.exe"
                tc["w64devkit_fetch"] = fetch(W64DEVKIT, sfx, log)
                tc["w64devkit_extract"] = sh([sfx, f"-o{work}", "-y"], timeout = 900, log = log)
            if (dk / "bin" / "g++.exe").is_file():
                tool_bin.append(str(dk / "bin"))
                env.update(CC = "gcc", CXX = "g++")
                tc["compiler"] = "w64devkit"
            else:
                missing.append("C++ compiler")
        env = {k.upper(): v for k, v in env.items()}
    else:
        tc["compiler"] = shutil.which("c++") or shutil.which("g++")
        if not tc["compiler"]:
            missing.append("C++ compiler on PATH")
    env["PATH"] = sep.join([*([str(bin_dir)] if bin_dir else []), *tool_bin, env.get("PATH", "")])
    for k, cmd in (("cmake", ["cmake", "--version"]), ("ninja", ["ninja", "--version"])):
        r = sh(cmd, timeout = 60, env = env)
        tc[k] = r["out"].strip().splitlines()[0][:100] if r["rc"] == 0 and r["out"].strip() else f"rc={r['rc']}"
        if r["rc"] != 0:
            missing.append(k)
    tc["missing"] = missing
    return tc, (None if missing else env)


PROBE_CMAKE = """
# unsloth lane probe (not part of the fork): ggml_soft_max Vulkan vs CPU
add_executable(softmax_probe ${CMAKE_CURRENT_SOURCE_DIR}/unsloth_probe/softmax_probe.cpp)
target_link_libraries(softmax_probe PRIVATE ggml)
if (SD_VULKAN)
    target_compile_definitions(softmax_probe PRIVATE PROBE_VULKAN=1)
endif()
"""


def build(a, src: Path, env: dict, tc: dict, log: Path, targets: list) -> dict:
    b = src / "build"
    rec: dict = {}
    if not (b / "CMakeCache.txt").is_file():
        # the published Vulkan bundle's layout (unsloth-sd-prebuilt.yml): shared ggml, backends as DLLs beside the
        # executables (Studio's ggml-vulkan device probe loads ggml-base + ggml-vulkan from the binary's dir)
        flags = ["-DCMAKE_BUILD_TYPE=Release", "-DSD_BUILD_EXAMPLES=ON", "-DSD_SERVER_BUILD_FRONTEND=OFF",
                 "-DSD_WEBP=OFF", "-DSD_WEBM=OFF", "-DGGML_NATIVE=OFF", "-DSD_BUILD_SHARED_LIBS=ON",
                 "-DSD_BUILD_SHARED_GGML_LIB=ON", "-DBUILD_SHARED_LIBS=ON", "-DGGML_BACKEND_DL=ON",
                 "-DGGML_CPU_ALL_VARIANTS=ON", f"-DSDCPP_BUILD_VERSION={PIN_TAG}", f"-DSDCPP_BUILD_COMMIT={FORK_SHA}"]
        if tc.get("compiler") == "msvc":
            flags.append("-DCMAKE_CXX_FLAGS=/bigobj")
        if a.backend == "vulkan":
            flags += ["-DSD_VULKAN=ON", "-DGGML_CCACHE=OFF"]
            if tc.get("vulkan_library"):
                flags.append(f"-DVulkan_LIBRARY={tc['vulkan_library']}")
        rec["configure"] = sh(["cmake", "-S", src, "-B", b, "-G", "Ninja", *flags], timeout = 900, env = env, log = log)
    jobs = int(os.environ.get("LANE_BUILD_JOBS") or min(os.cpu_count() or 8, 16))  # cc1plus peaks ~2 GB per job
    rec["build"] = sh(["cmake", "--build", b, "--config", "Release", "-j", str(jobs), "--target",
                       *targets], timeout = 7200, env = env, log = log)
    ext = ".exe" if WIN else ""
    rec["exe"] = {t: next((str(p) for p in b.rglob(t + ext) if p.is_file()), None) for t in targets}
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required = True, type = Path)
    ap.add_argument("--out", required = True, type = Path)
    ap.add_argument("--patch0083", required = True, type = Path)
    ap.add_argument("--probe-src", required = True, type = Path)
    ap.add_argument("--backend", default = "vulkan", choices = ("vulkan", "cpu"))
    ap.add_argument("--targets", default = "sd-cli,sd-server,softmax_probe")
    a = ap.parse_args()
    work = a.work.resolve()
    work.mkdir(parents = True, exist_ok = True)
    log = work / "c_build.log"
    res: dict = {"fork_sha": FORK_SHA, "backend": a.backend, "platform": sys.platform, "arms": {}}
    a.out.parent.mkdir(parents = True, exist_ok = True)

    def dump():
        a.out.write_text(json.dumps(res, indent = 1, default = str), encoding = "utf-8")

    targets = [t for t in a.targets.split(",") if t]
    tc, env = toolchain(a, work, log)
    res["toolchain"] = {k: v for k, v in tc.items() if k != "env"}
    dump()
    if env is None:
        res["error"] = f"toolchain missing: {tc.get('missing')}"
        dump()
        say(res["error"])
        return 0
    src = work / "src"
    if not (src / ".git").is_dir():
        res["clone"] = sh(["git", "clone", "-q", "--filter=blob:none", FORK, src], timeout = 1800, log = log)
    res["checkout"] = sh(["git", "-C", src, "checkout", "-q", "--detach", FORK_SHA], timeout = 600, log = log)
    res["submodule"] = sh(["git", "-C", src, "submodule", "update", "--init", "ggml"], timeout = 1800, log = log)
    head = sh(["git", "-C", src, "rev-parse", "HEAD"], timeout = 60)["out"].strip()
    res["src_head"] = head
    if head != FORK_SHA:
        res["error"] = f"checkout is {head}, not {FORK_SHA}"
        dump()
        return 0
    patches = sorted((src / "scripts" / "unsloth" / "ggml-patches").glob("*.patch"))
    res["series"] = []
    for p in patches:
        r = sh(["git", "-C", src / "ggml", "apply", p], timeout = 120, log = log)
        res["series"].append([p.name, r["rc"]])
        if r["rc"] != 0:
            res["error"] = f"series patch {p.name} did not apply: {r['out'][-400:]}"
            dump()
            return 0
    shader = src / "ggml" / "src" / "ggml-vulkan" / "vulkan-shaders"
    pdir = src / "unsloth_probe"
    pdir.mkdir(exist_ok = True)
    shutil.copy(a.probe_src, pdir / "softmax_probe.cpp")
    cm = src / "CMakeLists.txt"
    if "softmax_probe" not in cm.read_text(encoding = "utf-8"):
        with open(cm, "a", encoding = "utf-8") as fh:
            fh.write(PROBE_CMAKE)
    for arm in ("base", "head"):
        say(f"arm {arm}")
        rec: dict = {}
        if arm == "head":
            rec["apply_0083"] = sh(["git", "-C", src / "ggml", "apply", a.patch0083.resolve()], timeout = 120, log = log)
            if rec["apply_0083"]["rc"] != 0:
                res["arms"][arm] = rec
                res["error"] = "0083 did not apply"
                dump()
                return 0
        rec["shader_lines"] = {f.name: [ln.strip() for ln in f.read_text(encoding = "utf-8").splitlines()
                                        if "vals[tid] = max(" in ln] for f in sorted(shader.glob("soft_max_large[23].comp"))}
        rec["ggml_diff_stat"] = sh(["git", "-C", src / "ggml", "diff", "--stat"], timeout = 60)["out"][-600:]
        rec["build"] = build(a, src, env, tc, log, targets)
        dest = work / f"sdcpp_{arm}"
        dest.mkdir(exist_ok = True)
        copied = {}
        bindir = next((Path(p).parent for p in (rec["build"].get("exe") or {}).values() if p), None)
        if bindir is not None:  # the whole bin dir: executables + ggml / stable-diffusion shared libs
            for f in bindir.iterdir():
                if f.is_file():
                    shutil.copy(f, dest / f.name)
            rec["bin_files"] = sorted(f.name for f in dest.iterdir())
        for t, p in (rec["build"].get("exe") or {}).items():
            if p:
                copied[t] = {"path": str(dest / Path(p).name), "sha256": sha(Path(p))}
        # Studio reads the installer's record beside the binary for its allowlisted-tag checks (whole-image Vulkan
        # VAE, chunked attention); this is a source build of that same pinned commit and series (+0083 on head).
        (dest / ".unsloth-sd-cpp-install.json").write_text(json.dumps(
            {"tag": PIN_TAG, "source": "amd lane source build", "arm": arm, "fork_sha": FORK_SHA}), encoding = "utf-8")
        rec["copied"] = copied
        if "sd-cli" in copied:
            rec["version"] = sh([copied["sd-cli"]["path"], "--version"], timeout = 120, env = env)["out"][-300:]
        if "softmax_probe" in copied:
            pj = work / f"softmax_{arm}.json"
            rec["probe_run"] = sh([copied["softmax_probe"]["path"], pj], timeout = 1800, env = env, log = log,
                                  cwd = str(dest))
            try:
                rec["softmax"] = json.loads(pj.read_text(encoding = "utf-8"))
            except Exception as e:  # noqa: BLE001
                rec["softmax"] = {"error": f"{type(e).__name__}: {e}"}
        res["arms"][arm] = rec
        dump()
    res["total_s"] = round(time.time() - T0, 1)
    dump()
    say("done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
