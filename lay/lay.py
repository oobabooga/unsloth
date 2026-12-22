#!/usr/bin/env python3
"""Build and server helpers: the published llama.cpp source archive b13171-mix-036ab38 (bins A = plus one test) and the change under test (bins B)."""
import json, os, re, shutil, subprocess, sys, time
import vks as V

HERE = os.path.dirname(os.path.abspath(__file__)); log = V.log
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz", "06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2")
HF = {"qwen4": ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad", [
    ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", "df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6", 24719106144),
    ("UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4", 11520258240)])}


def sh(cmd, lf, **kw):
    return V.run(cmd, os.path.join(V.OUT, lf), **kw)


def host():
    r = {}
    try:
        if V.WIN:
            o = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor | Measure-Object LoadPercentage -Average).Average; "
                                "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"], capture_output=True, text=True, timeout=60).stdout.split()
            r = {"cpu_load_pct": float(o[0]), "ram_free_mib": int(o[1]) // 1024}
        else:
            r = {"load1": os.getloadavg()[0], "ram_free_mib": int(re.search(r"MemAvailable:\s+(\d+)", open("/proc/meminfo").read()).group(1)) // 1024}
    except Exception as e:  # noqa: BLE001
        r = {"err": repr(e)}
    return r


def build(W, be, st):
    Sd = os.path.join(W, "llama_src")  # not "src": the runner preamble creates an empty one
    if not os.path.isdir(Sd):
        f = os.path.join(W, "dl", "src.tar.gz"); ok, msg = V.fetch(SRC[0], f, SRC[1]); log("source", msg); shutil.rmtree(Sd + "_x", ignore_errors=True); os.makedirs(Sd + "_x")
        if not ok or sh(["tar", "-xzf", f, "-C", Sd + "_x"], "patch.log"): st["void"].append("source archive: %s" % msg); return None
        os.rename(os.path.join(Sd + "_x", os.listdir(Sd + "_x")[0]), Sd); subprocess.run(["git", "-C", Sd, "init", "-q"])
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF",
             "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF"]
    if be == "vk":
        r = V.vk_env(W)
        if r is None:
            st["void"].append("Vulkan SDK"); return None
        env, extra = r
        flags += ["-DGGML_VULKAN=ON"] + extra
    else:
        env = dict(os.environ); C = "/opt/rocm/lib/llvm/bin/clang"
        flags += ["-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151", "-DGGML_HIP_ROCWMMA_FATTN=OFF", "-DCMAKE_PREFIX_PATH=/opt/rocm", "-DCMAKE_C_COMPILER=" + C,
                  "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++", "-DBUILD_SHARED_LIBS=ON",
                  "-DCMAKE_INSTALL_RPATH=$ORIGIN", "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"]
    out = {}
    for arm in ("A", "B"):
        t = time.time(); pf = os.path.join(HERE, arm.lower() + ".patch")
        if sh(["git", "-C", Sd, "apply", pf], "patch.log"):
            st["void"].append("%s.patch does not apply" % arm.lower()); return None
        Bd = os.path.join(W, "build")
        if sh(["cmake", "-S", Sd, "-B", Bd] + flags, "cmake.log", env=env) or \
                sh(["cmake", "--build", Bd, "--target"] + V.TARGETS + ["-j", str(os.cpu_count() or 16)], "build_%s.log" % arm, env=env):
            st["void"].append("build %s failed" % arm); return None
        d = os.path.join(W, "bins", arm); shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
        out[arm] = d; log("built", arm, "%d s" % (time.time() - t))
    return out


class Srv(V.Server):
    def __init__(self, d, mpath, tail, env, tag, threads):
        self.lf = os.path.join(V.OUT, "srv_%s.log" % tag)
        vb = [] if ("--verbosity" in tail or "-lv" in tail) else ["--verbosity", "4"]
        self.cmd = [V.tool(d, "llama-server"), "-m", mpath] + tail + vb + ["--threads", str(threads), "--host", "127.0.0.1", "--port", str(V.PORT)]
        self.f = open(self.lf, "w", encoding="utf-8", errors="replace")
        self.f.write("$ %s\n" % " ".join(self.cmd)); self.f.flush()
        self.t0 = time.time(); self.load_s = None
        self.p = subprocess.Popen(self.cmd, stdout=self.f, stderr=subprocess.STDOUT, env=V.arm_env(d, "OFF", env))


def capture(W, bins, key, mpath, cap_py, st):
    j = os.path.join(V.OUT, "sargv", key + ".json"); os.makedirs(os.path.dirname(j), exist_ok=True)
    e = V.arm_env(bins["B"], "OFF"); e["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([cap_py, "-X", "utf8", os.path.join(HERE, "studio_argv_real.py"), "--studio", os.path.join(W, "unsloth", "studio", "backend"),
                        "--fakebin", V.tool(bins["B"], "llama-server"), "--model", mpath, "--ctx", "0", "--spec", "auto", "--label", key, "--out-json", j],
                       capture_output=True, text=True, env=e, timeout=900, encoding="utf-8", errors="replace")
    open(j[:-5] + ".log", "w", encoding="utf-8").write(r.stdout + r.stderr)
    try:
        d = json.load(open(j, encoding="utf-8"))
        if d.get("argv"):
            env = {k: v for k, v in (d.get("env_added") or {}).items() if k not in ("PATH", "LD_LIBRARY_PATH")}
            st["argv"][key] = {"source": "studio", "tail": V.clean(d["argv"]), "env": env}
    except Exception as ex:  # noqa: BLE001
        log("capture", key, repr(ex))
    if key not in st["argv"]:
        st["argv"][key] = {"source": "fallback", "tail": ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "131072", "-ngl", "99", "--fit", "off", "--jinja"], "env": {}}
        st["warn"].append("ARGV=fallback for %s: %s" % (key, (r.stdout + r.stderr)[-600:]))
    log("argv", key, json.dumps(st["argv"][key])[:1500])


def save(st):
    json.dump({k: v for k, v in st.items() if not k.startswith("_")}, open(os.path.join(V.OUT, "lay_status.json"), "w", encoding="utf-8"), indent=1)

