#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""r277vk.py: ws33 QUEUE_VERIFY row 277 (g15 r48 48b, GGML_VK_NVFP4_MMV=1) on AMD CI gfx1151 Vulkan (Linux RADV / Windows 11 AMD).

Source: public unslothai/llama.cpp release source b13171-mix-036ab38 (r14.2, sha256 checked). Two trees, two builds:
  base    = release source as is
  patched = release source + 48b-vk-nvfp4-mmv-moe.r142.patch (sha256 checked; switch default off)
Arms: BASE (base binary), OFF (patched binary, switch unset), ON (patched, GGML_VK_NVFP4_MMV=1), OFF_aa (OFF again, A/A).
Phases: build x2 -> device gate -> ops (test-backend-ops -o MUL_MAT / MUL_MAT_ID / MOE_DOWN_SUM / MUL_MAT_FUSION, BASE / OFF / ON)
-> argv probe -> A/A probe -> text (12 long chat prompts, greedy, top-20 logprobs, per arm) -> KLD vs OFF (-c 4096, -ub 1 and
-ub 4) -> timing matrix (configs studio + dspark, arms OFF / ON / OFF_aa, rotated rounds, fresh server per launch: d0 + chat).
No token or secret is used; models are public at pinned revisions (sha256 = LFS oid).
  python -u r277vk.py --work DIR --os linux|windows [--rounds 3] [--budget-min 150]
Exit 0 = status written (out/r277_status.json, out/SUMMARY277.md); 3 = VOID before any measurement.
"""
import argparse, gzip, hashlib, json, os, platform, re, shutil, statistics as stt, subprocess, sys, tarfile, threading, time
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
DIFF, DIFF_SHA = "48b-vk-nvfp4-mmv-moe.r142fix.patch", "9008fd5c9b828f3ae0332e8671ffb8b948488d244bd9657d969371487ebbebd0"
TARGETS = ["llama-server", "llama-perplexity", "test-backend-ops"]
HF = "https://huggingface.co/%s/resolve/%s/%s"
MODELS = [("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "Inkling-2-Mini-UD-Q4_K_XL.gguf",
           "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736),
          ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "dspark-Inkling-2-Mini-Q8_0.gguf",
           "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0", 503889952)]
SW = "GGML_VK_NVFP4_MMV"
ARM_BIN = {"BASE": "base", "OFF": "vk", "ON": "vk", "OFF_aa": "vk"}
ARM_ENV = {"BASE": {}, "OFF": {}, "ON": {SW: "1"}, "OFF_aa": {}}
ENG = {"mmv": r"dedicated packed32 NVFP4 mat-vec engaged", "moe": r"dedicated packed32 NVFP4 MoE dot engaged"}
OPS = ["MUL_MAT", "MUL_MAT_ID", "MOE_DOWN_SUM", "MUL_MAT_FUSION"]
DEV = "Vulkan0"
# Studio's own llama-server argv for Inkling-2-Mini UD-Q4_K_XL on this host type (gfx1151 Vulkan), captured by Studio main
# 20156558 (2026-12-21) in plan-only mode in ws33 row 247 (outputs/row247_amd/leg2/{l2,w}/.../r247_status.json, group i12
# studio_capture.tail). --mmproj dropped (vision projector, text-only bench); everything else as captured.
STUDIO = {
    "linux": ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "1048576", "--cache-ram", "39248", "--video-fps", "1",
              "--video-timestamp-interval", "2000", "-ngl", "-1", "--fit", "off", "--metrics", "--kv-unified", "--jinja", "--verbosity", "4",
              "--spec-default", "--chat-template-kwargs", '{"reasoning_effort": "high"}', "--ctx-checkpoints", "9", "--device", "Vulkan0"],
    "windows": ["--parallel", "4", "--flash-attn", "on", "--no-context-shift", "-c", "1048576", "--video-fps", "1",
                "--video-timestamp-interval", "2000", "-ngl", "-1", "--fit", "off", "--metrics", "--kv-unified", "--threads", "2", "--jinja",
                "--verbosity", "4", "--spec-default", "--chat-template-kwargs", '{"reasoning_effort": "high"}', "--ctx-checkpoints", "10",
                "--device", "Vulkan0"]}
# DSpark verify config (Studio's 12-20 Inkling argv used the dspark drafter: r157vk capture), -c reduced to 65536
DSPARK = ["--parallel", "1", "--flash-attn", "on", "--no-context-shift", "-c", "65536", "-ngl", "-1", "--fit", "off", "--jinja",
          "--verbosity", "4", "--model-draft", "@D:dspark-Inkling-2-Mini-Q8_0.gguf", "--spec-type", "draft-dspark", "--spec-draft-n-max", "2",
          "--spec-draft-n-ubatch", "64", "--no-spec-draft-backend-sampling", "--chat-template-kwargs", '{"reasoning_effort": "high"}',
          "--device", "Vulkan0"]
KLD_CFG = {"ub1": ["-c", "4096", "-b", "4096", "-ub", "1", "--chunks", "1"],     # decode path: cols=1 mat-vec + MoE dot
           "ub4": ["-c", "4096", "-b", "4096", "-ub", "4", "--chunks", "2"]}     # verify-like: cols=4
PORT = int(os.environ.get("R277_PORT", "18777"))
T0 = time.time()
LOGL = []
OUT = None


def log(*a):
    s = "%s [%5.0fs] %s" % (time.strftime("%H:%M:%S"), time.time() - T0, " ".join(str(x) for x in a))
    print(s, flush=True)
    LOGL.append(s)


def fetch(url, dest, sha=None, size=None):
    """sha256-checked download; AMD_CI_CACHE_ROOT (per-machine cache from the preamble) as in the r157 kit."""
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


def prepare_source(W, st, variant):
    tgz = os.path.join(W, "dl", os.path.basename(SRC_URL))
    ok, msg = fetch(SRC_URL, tgz, SRC_SHA)
    log("source", variant, msg)
    if not ok:
        st["void"].append("source: " + msg); return None
    S = os.path.join(W, "src_" + variant)
    shutil.rmtree(S, ignore_errors=True); os.makedirs(S)
    with tarfile.open(tgz) as tf:
        tf.extractall(S)
    S = os.path.join(S, os.listdir(S)[0])
    if variant == "vk":
        df = os.path.join(HERE, DIFF)
        if hashlib.sha256(open(df, "rb").read()).hexdigest() != DIFF_SHA:
            st["void"].append("%s sha mismatch" % DIFF); return None
        for c in (["init", "-q"], ["config", "core.autocrlf", "false"]):
            subprocess.call(["git", "-C", S] + c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if run(["git", "-C", S, "apply", "--whitespace=nowarn", df], os.path.join(OUT, "patch.log")):
            st["void"].append("%s does not apply (patch.log)" % DIFF); return None
        if not os.path.exists(os.path.join(S, "ggml", "src", "ggml-vulkan", "vulkan-shaders", "mul_mat_vec_nvfp4.comp")):
            st["void"].append("patch applied but mul_mat_vec_nvfp4.comp missing"); return None
        st["src"] = "release %s + %s (sha %s)" % (TAG, DIFF, DIFF_SHA[:12])
    return S


def build(W, S, st, variant, tc):
    env, extra = tc
    Bd = os.path.join(W, "build_" + variant)
    flags = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF",
             "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF", "-DGGML_VULKAN=ON"] + extra
    t = time.time()
    if run(["cmake", "-S", S, "-B", Bd] + flags, os.path.join(OUT, "cmake_%s.log" % variant), env=env):
        st["void"].append("cmake %s failed" % variant); return None
    if run(["cmake", "--build", Bd, "--target"] + TARGETS + ["-j", str(os.cpu_count() or 16)], os.path.join(OUT, "build_%s.log" % variant), env=env):
        st["void"].append("build %s failed (build_%s.log)" % (variant, variant)); return None
    d = os.path.join(W, "bins", variant)
    shutil.copytree(os.path.join(Bd, "bin"), d, dirs_exist_ok=True)
    if not WIN:
        for root, _, files in os.walk(Bd):
            for f in files:
                if ".so" in f and not os.path.exists(os.path.join(d, f)):
                    shutil.copy2(os.path.join(root, f), d, follow_symlinks=True)
    st.setdefault("build_s", {})[variant] = round(time.time() - t)
    log("built %s in %d s -> %s" % (variant, st["build_s"][variant], d))
    return d


# ------------------------------------------------------------------ helpers
BINS = {}


def tool(arm, name):
    return os.path.join(BINS[ARM_BIN[arm]], name + EXE)


def bin_env(arm, extra=None):
    d = BINS[ARM_BIN[arm]]
    e = dict(os.environ)
    if WIN:
        e["PATH"] = d + os.pathsep + e.get("PATH", "")
    else:
        e["LD_LIBRARY_PATH"] = d + os.pathsep + e.get("LD_LIBRARY_PATH", "")
    e.update(ARM_ENV[arm])
    e.update(extra or {})
    return e


def http(url, body=None, timeout=3600):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def eng_in(txt):
    return {k: len(re.findall(p, txt)) for k, p in ENG.items()}


# ------------------------------------------------------------------ ops
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def parse_ops(txt):
    txt = ANSI.sub("", txt)
    res = []
    for m in re.finditer(r"^\s+([A-Z_0-9]+)\((.*)\): (OK|FAIL|not supported)", txt, re.M):
        res.append(("%s(%s)" % (m.group(1), m.group(2)), m.group(3)))
    sm = re.search(r"^\s+(\d+)/(\d+) tests passed", txt, re.M)
    return res, ((int(sm.group(1)), int(sm.group(2))) if sm else None)


def ops_phase(st, deadline):
    """test-backend-ops test -b Vulkan0 -o <op> per arm BASE / OFF / ON (full op suites, no -p filter).
    Gate per op: ON ran > 0 nvfp4 cases OK, ON failures == OFF failures == BASE failures (as sets), case lists identical,
    summary N/M consistent, rc 0 (or same as OFF), OFF/BASE print no engagement line, ON prints the expected one."""
    out = {}
    for op in OPS:
        r = {}
        for arm in ("BASE", "OFF", "ON"):
            if time.time() > deadline:
                r[arm] = {"skipped": "budget"}; continue
            f = os.path.join(OUT, "ops", "%s_%s.txt" % (op, arm)); os.makedirs(os.path.dirname(f), exist_ok=True)
            t = time.time()
            rc = run([tool(arm, "test-backend-ops"), "test", "-b", DEV, "-o", op], f, env=bin_env(arm), timeout=2700)
            txt = open(f, encoding="utf-8", errors="replace").read()
            p, sm = parse_ops(txt)
            nv = [(k, v) for k, v in p if "nvfp4" in k]
            r[arm] = {"rc": rc, "s": round(time.time() - t), "cases": len(p), "ok": sum(v == "OK" for _, v in p),
                      "fail": sorted({k for k, v in p if v == "FAIL"}), "unsupported": sum(v == "not supported" for _, v in p),
                      "nvfp4_ok": sum(v == "OK" for _, v in nv), "nvfp4_fail": sum(v == "FAIL" for _, v in nv),
                      "nvfp4_unsupported": sum(v == "not supported" for _, v in nv), "summary": sm, "eng": eng_in(txt),
                      "case_hash": md5("\n".join(sorted(k for k, _ in p)))}
        if any("skipped" in r.get(a, {}) for a in ("BASE", "OFF", "ON")):
            r["ok_gate"] = None
        else:
            on, off, base = r["ON"], r["OFF"], r["BASE"]
            r["new_fail_vs_off"] = sorted(set(on["fail"]) - set(off["fail"]))[:30]
            r["off_vs_base_fail_diff"] = sorted(set(off["fail"]) ^ set(base["fail"]))[:30]
            r["same_cases"] = on["case_hash"] == off["case_hash"] == base["case_hash"]
            r["summary_ok"] = on["summary"] is not None and on["summary"][1] == on["ok"] + len(on["fail"]) or (
                on["summary"] is not None and on["summary"][0] == on["ok"])
            r["leak"] = any(v > 0 for a in ("OFF", "BASE") for v in r[a]["eng"].values())
            r["ok_gate"] = (on["nvfp4_ok"] > 0 and not r["new_fail_vs_off"] and set(on["fail"]) == set(off["fail"]) and
                            (on["rc"] == 0 or on["rc"] == off["rc"]) and r["same_cases"] and not r["leak"])
        for a in ("BASE", "OFF", "ON"):
            if "fail" in r.get(a, {}):
                r[a]["nfail"] = len(r[a]["fail"]); r[a]["fail"] = r[a]["fail"][:30]
        out[op] = r
        log("ops", op, json.dumps({a: {k: v for k, v in r[a].items() if k not in ("fail", "case_hash")} for a in ("BASE", "OFF", "ON")}),
            "gate", r["ok_gate"])
    st["ops"] = out


# ------------------------------------------------------------------ server + scenarios
class Server:
    def __init__(self, mpath, tail, arm, tag):
        self.lf = os.path.join(OUT, "srv", "srv_%s.log" % tag); os.makedirs(os.path.dirname(self.lf), exist_ok=True)
        self.cmd = [tool(arm, "llama-server"), "-m", mpath] + tail + ["--host", "127.0.0.1", "--port", str(PORT)]
        e = bin_env(arm)
        self.f = open(self.lf, "w", encoding="utf-8", errors="replace")
        self.f.write("$ arm=%s bin=%s env=%s %s\n" % (arm, ARM_BIN[arm], json.dumps(ARM_ENV[arm]), " ".join(self.cmd))); self.f.flush()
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

    def chat(self, messages, n, **kw):
        body = {"messages": messages, "max_tokens": n, "temperature": 0, "top_k": 1, "seed": 1}
        body.update(kw)
        return http("http://127.0.0.1:%d/v1/chat/completions" % PORT, body)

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


def prompts():
    w = wiki()
    ex = [w[40000 + 61000 * i: 40000 + 61000 * i + 6000] for i in range(6)]   # ~1.4k tokens each
    p = [
        "Write a detailed, multi-section technical essay on how a modern CPU executes instructions out of order: cover the "
        "front end, register renaming, the reorder buffer, reservation stations, memory disambiguation and branch prediction, "
        "with a worked example of a short loop.",
        "Implement, in Python, a complete LRU cache class with O(1) get and put using a hash map and a doubly linked list. "
        "Then write unit tests for it, explain each method line by line, and analyse the time and space complexity.",
        "A train leaves city A at 9:00 travelling at 80 km/h towards city B, 520 km away. A second train leaves city B at 10:30 "
        "travelling towards A at 110 km/h. At what time and at what distance from A do they meet? Show every step, then verify "
        "the answer two different ways, and generalise the method.",
        "Compare and contrast the economic policies of three different historical periods of your choice. For each, describe "
        "the context, the main measures taken, their short and long term effects, and the lessons modern policy makers draw.",
        "Explain the proof that there are infinitely many prime numbers, then prove that the square root of 2 is irrational, "
        "then explain Cantor's diagonal argument. Make each proof rigorous and comment on the common structure.",
        "Write a short story (at least 600 words) about an old lighthouse keeper who discovers a message in a bottle that "
        "seems to be written by his younger self. Include dialogue and a twist ending.",
    ]
    for i, e in enumerate(ex):
        q = ["Summarise the following text in detail, then list the five most important facts it states:",
             "Read the text below and write ten quiz questions about it, each with its answer:",
             "Rewrite the following text as a structured outline with headings and bullet points, then critique its style:"][i % 3]
        p.append(q + "\n\n" + e)
    return p   # 12 prompts


def text_launch(mpath, tail, arm, n_tok=400):
    """greedy chat on 12 long prompts; reasoning_content + content hashed; tokens + top-20 logprobs saved."""
    s = Server(mpath, tail, arm, "text_%s" % arm)
    res = {"arm": arm, "items": []}
    try:
        if not s.wait():
            res["error"] = "server not healthy rc=%s" % s.p.poll()
        else:
            res["load_s"] = s.load_s
            for i, pr in enumerate(prompts()):
                r = s.chat([{"role": "user", "content": pr}], n_tok, logprobs=True, top_logprobs=20)
                ch = r["choices"][0]; m = ch.get("message", {})
                lp = (ch.get("logprobs") or {}).get("content") or []
                toks = [x.get("token") for x in lp]
                top = [[(t.get("token"), t.get("logprob")) for t in (x.get("top_logprobs") or [])] for x in lp]
                rc_, ct = m.get("reasoning_content") or "", m.get("content") or ""
                tm = r.get("timings", {})
                res["items"].append({"i": i, "hash": md5("R:" + rc_ + "\nC:" + ct), "reasoning_len": len(rc_), "content_len": len(ct),
                                     "finish": ch.get("finish_reason"), "n_lp": len(lp), "toks": toks, "top": top,
                                     "predicted_n": tm.get("predicted_n"), "prompt_n": tm.get("prompt_n"),
                                     "tps": tm.get("predicted_per_second")})
    except Exception as ex:  # noqa: BLE001
        res["error"] = "%s: %s" % (type(ex).__name__, ex)
    finally:
        s.stop()
    res["eng"] = eng_in(open(s.lf, encoding="utf-8", errors="replace").read())
    os.makedirs(os.path.join(OUT, "texts"), exist_ok=True)
    with gzip.open(os.path.join(OUT, "texts", "%s.json.gz" % arm), "wt", encoding="utf-8") as f:
        json.dump(res, f)
    log("text", arm, res.get("error"), "eng", res["eng"], [(x["hash"][:8], x["predicted_n"], x["finish"]) for x in res["items"]])
    return res


def compare_text(a, b):
    """a = reference arm (OFF), b = candidate. Per prompt: hash equal, first token divergence, top-20 id/order agreement and
    max |dlogprob| over the common greedy prefix."""
    rows = []
    for x, y in zip(a.get("items", []), b.get("items", [])):
        n = min(len(x["toks"]), len(y["toks"]))
        div = next((k for k in range(n) if x["toks"][k] != y["toks"][k]), None)
        pre = div if div is not None else n
        mx, set_diff, ord_diff = 0.0, 0, 0
        for k in range(pre):
            tx, ty = x["top"][k], y["top"][k]
            dx = {t: l for t, l in tx}; dy = {t: l for t, l in ty}
            if set(dx) != set(dy):
                set_diff += 1
            if [t for t, _ in tx] != [t for t, _ in ty]:
                ord_diff += 1
            for t in set(dx) & set(dy):
                if dx[t] is not None and dy[t] is not None:
                    mx = max(mx, abs(dx[t] - dy[t]))
        rows.append({"i": x["i"], "same_hash": x["hash"] == y["hash"], "first_div_tok": div, "n_ref": len(x["toks"]), "n_cand": len(y["toks"]),
                     "top20_set_diff_pos": set_diff, "top20_order_diff_pos": ord_diff, "max_abs_dlogprob": mx, "compared_pos": pre})
    return {"n": len(rows), "differ": [r["i"] for r in rows if not r["same_hash"]], "rows": rows,
            "max_abs_dlogprob": max([r["max_abs_dlogprob"] for r in rows] or [None]),
            "top20_set_diff_pos": sum(r["top20_set_diff_pos"] for r in rows), "top20_order_diff_pos": sum(r["top20_order_diff_pos"] for r in rows)}


def kld_phase(W, mpath, st):
    res = {}
    for name, args in KLD_CFG.items():
        base_f = os.path.join(W, "kld_base_%s.bin" % name)
        common = ["-m", mpath, "-ngl", "99", "-fa", "on", "-dev", DEV, "-f", os.path.join(HERE, "wiki.test.raw")] + args
        lf0 = os.path.join(OUT, "kld_%s_OFF_base.log" % name)
        t = time.time()
        r = {"args": args, "base_rc": run([tool("OFF", "llama-perplexity")] + common + ["--kl-divergence-base", base_f], lf0,
                                          env=bin_env("OFF"), timeout=3600), "base_s": round(time.time() - t)}
        txt0 = open(lf0, encoding="utf-8", errors="replace").read()
        r["base_eng"] = eng_in(txt0)
        pp = re.search(r"Final estimate: PPL = ([0-9.]+)", txt0)
        r["base_ppl"] = float(pp.group(1)) if pp else None
        if r["base_rc"] == 0:
            for arm in ("ON", "OFF_aa", "BASE"):
                lf = os.path.join(OUT, "kld_%s_%s.log" % (name, arm))
                t = time.time()
                rc = run([tool(arm, "llama-perplexity")] + common + ["--kl-divergence-base", base_f, "--kl-divergence"], lf,
                         env=bin_env(arm), timeout=3600)
                txt = open(lf, encoding="utf-8", errors="replace").read()

                def g(pat):
                    m = re.search(pat, txt, re.M)
                    return float(m.group(1)) if m else None
                r[arm] = {"rc": rc, "mean_kld": g(r"^Mean\s+KLD:\s+([-0-9.e]+)"), "max_kld": g(r"^Maximum KLD:\s+([-0-9.e]+)"),
                          "kld_999": g(r"^99\.9%\s+KLD:\s+([-0-9.e]+)"), "same_top_p": g(r"^Same top p:\s+([-0-9.e]+)"),
                          "rms_dp": g(r"^RMS Δp\s*:\s+([-0-9.e]+)"), "n_tokens_note": g(r"^====== KL divergence statistics"),
                          "eng": eng_in(txt), "s": round(time.time() - t)}
        try:
            os.remove(base_f)
        except OSError:
            pass
        res[name] = r
        log("kld", name, json.dumps(r))
    st["kld"] = res


def chat_turns(s):
    msgs = [{"role": "user", "content": "Write a long, detailed story about a lighthouse keeper and the sea."}]
    n, ms, hs = 0, 0.0, []
    for q in ("Continue the story with a storm and a rescue.", "Now write the epilogue, ten years later."):
        r = s.chat(msgs, 256)
        tm = r.get("timings", {}); m = r["choices"][0]["message"]
        n += tm.get("predicted_n") or 0; ms += tm.get("predicted_ms") or 0
        hs.append(md5((m.get("reasoning_content") or "") + "|" + (m.get("content") or "")))
        msgs += [{"role": "assistant", "content": m.get("content") or ""}, {"role": "user", "content": q}]
    r = s.chat(msgs, 256)
    tm = r.get("timings", {}); m = r["choices"][0]["message"]
    n += tm.get("predicted_n") or 0; ms += tm.get("predicted_ms") or 0
    hs.append(md5((m.get("reasoning_content") or "") + "|" + (m.get("content") or "")))
    return {"n": n, "tps": n / (ms / 1000.0) if ms else None, "md5": md5("".join(hs))}


def launch(mpath, tail, arm, tag, scen):
    s = Server(mpath, tail, arm, tag)
    row = {"arm": arm, "tag": tag}
    try:
        if not s.wait():
            row["error"] = "server not healthy rc=%s" % s.p.poll()
        else:
            row["load_s"] = s.load_s
            s.complete("Hello", 8)   # warm-up (first-use pipelines)
            if "d0" in scen:
                r = s.complete("Write a long, detailed story about a lighthouse keeper and the sea.", 256)
                tm = r["timings"]
                row["d0"] = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"), "md5": md5(r["content"]),
                             "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted")}
            if "chat" in scen:
                row["chat"] = chat_turns(s)
    except Exception as ex:  # noqa: BLE001
        row["error"] = "%s: %s" % (type(ex).__name__, ex)
    finally:
        s.stop()
    txt = open(s.lf, encoding="utf-8", errors="replace").read()
    row["eng"] = eng_in(txt)
    row["oom"] = bool(re.search(r"ErrorOutOfDeviceMemory|failed to allocate", txt))
    row["wall_s"] = round(time.time() - s.t0, 1)
    log("launch", tag, json.dumps({k: v for k, v in row.items()})[:600])
    return row


def orders(arms, rd):
    k = rd % 3
    return list(arms) if k == 0 else (list(reversed(arms)) if k == 1 else arms[1:] + arms[:1])


def med(v):
    v = [x for x in v if x]
    return stt.median(v) if v else None


# ------------------------------------------------------------------ summary
def summarise(st):
    L = ["# row 277 (g15 r48 48b, GGML_VK_NVFP4_MMV=1) on AMD CI gfx1151 Vulkan (%s)" % st["os"], ""]
    L.append("- source: %s; builds %s; devices %s" % (st.get("src"), st.get("build_s"), st.get("devices")))
    L.append("- argv: %s (%s)" % (st.get("argv_source"), " ".join(st.get("studio_tail") or [])))
    L.append("- void: %s; warn: %s; not run: %s" % (st["void"], st["warn"], st["not_run"]))
    L.append("")
    L.append("## test-backend-ops (Vulkan0, full op suites)")
    L.append("| op | arm | rc | cases | ok | fail | unsupported | nvfp4 ok/fail/unsup | eng mmv/moe | s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for op, r in (st.get("ops") or {}).items():
        for a in ("BASE", "OFF", "ON"):
            x = r.get(a, {})
            if "skipped" in x:
                L.append("| %s | %s | skipped |||||||" % (op, a)); continue
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s/%s/%s | %s/%s | %s |" % (op, a, x.get("rc"), x.get("cases"), x.get("ok"), x.get("nfail"),
                     x.get("unsupported"), x.get("nvfp4_ok"), x.get("nvfp4_fail"), x.get("nvfp4_unsupported"), x.get("eng", {}).get("mmv"),
                     x.get("eng", {}).get("moe"), x.get("s")))
        L.append("| %s | gate | %s | new fail vs OFF %s | OFF^BASE %s | same cases %s | leak %s |||||" % (
            op, r.get("ok_gate"), r.get("new_fail_vs_off"), r.get("off_vs_base_fail_diff"), r.get("same_cases"), r.get("leak")))
    L.append("")
    L.append("## Text exactness (12 long chat prompts, greedy, 400 tokens, reasoning_content + content hashed; ref = OFF)")
    for arm, c in (st.get("text_cmp") or {}).items():
        L.append("- %s vs OFF: differ %d/%d %s; max |dlogprob| top-20 %s; top-20 set-diff positions %s, order-diff positions %s; first div %s" % (
            arm, len(c["differ"]), c["n"], c["differ"], c["max_abs_dlogprob"], c["top20_set_diff_pos"], c["top20_order_diff_pos"],
            [(r["i"], r["first_div_tok"]) for r in c["rows"] if r["first_div_tok"] is not None]))
    L.append("- engagement per text launch: %s" % json.dumps(st.get("text_eng")))
    L.append("")
    L.append("## KLD vs OFF (llama-perplexity, wiki.test.raw, -c 4096)")
    L.append("| cfg | arm | mean KLD | max KLD | 99.9%% KLD | same top p | RMS dp | eng mmv/moe | s |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for name, r in (st.get("kld") or {}).items():
        L.append("| %s | OFF base | rc %s | ppl %s | | | | %s/%s | %s |" % (name, r.get("base_rc"), r.get("base_ppl"), r.get("base_eng", {}).get("mmv"),
                 r.get("base_eng", {}).get("moe"), r.get("base_s")))
        for a in ("ON", "OFF_aa", "BASE"):
            x = r.get(a)
            if x:
                L.append("| %s | %s | %s | %s | %s | %s | %s | %s/%s | %s |" % (name, a, x["mean_kld"], x["max_kld"], x["kld_999"], x["same_top_p"],
                         x["rms_dp"], x["eng"]["mmv"], x["eng"]["moe"], x["s"]))
    L.append("")
    L.append("## Timing (decode tok/s, median of rounds; fresh server per launch)")
    L.append("A/A probe: %s" % json.dumps(st.get("aa")))
    rows = st.get("rows") or []
    for cfg in ("studio", "dspark"):
        rr = [r for r in rows if r.get("cfg") == cfg]
        if not rr:
            continue
        L.append("")
        L.append("### %s" % cfg)
        L.append("| arm | d0 tps per round | d0 median | chat tps per round | chat median | eng mmv/moe | errors |")
        L.append("|---|---|---|---|---|---|---|")
        for a in ("OFF", "ON", "OFF_aa"):
            ra = [r for r in rr if r["arm"] == a]
            d0 = [r.get("d0", {}).get("tps") for r in ra]; ch = [r.get("chat", {}).get("tps") for r in ra]
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (a, [round(x, 2) if x else x for x in d0], med(d0) and round(med(d0), 2),
                     [round(x, 2) if x else x for x in ch], med(ch) and round(med(ch), 2),
                     [(r["eng"]["mmv"], r["eng"]["moe"]) for r in ra][:1], [r.get("error") for r in ra if r.get("error")]))
        g = (st.get("gains") or {}).get(cfg, {})
        L.append("")
        L.append("gains vs OFF (median of per-round ratios, %%): %s" % json.dumps(g))
    L.append("")
    L.append("## Verdict (this leg): %s" % json.dumps(st.get("verdict")))
    return "\n".join(L) + "\n"


def gains(rows):
    out = {}
    for cfg in ("studio", "dspark"):
        rr = [r for r in rows if r.get("cfg") == cfg]
        g = {}
        for sc in ("d0", "chat"):
            for a in ("ON", "OFF_aa"):
                rat = []
                for rd in sorted({r["round"] for r in rr}):
                    x = [r for r in rr if r["round"] == rd and r["arm"] == "OFF" and r.get(sc, {}).get("tps")]
                    y = [r for r in rr if r["round"] == rd and r["arm"] == a and r.get(sc, {}).get("tps")]
                    if x and y:
                        rat.append(y[0][sc]["tps"] / x[0][sc]["tps"] - 1)
                g["%s_%s" % (a, sc)] = round(100 * stt.median(rat), 2) if rat else None
                g["%s_%s_rounds" % (a, sc)] = [round(100 * v, 2) for v in rat]
        if rr:
            out[cfg] = g
    return out


def verdict(st):
    v = {"gates": []}
    ops = st.get("ops") or {}
    ops_ok = bool(ops) and all(r.get("ok_gate") for r in ops.values())
    if not ops_ok:
        v["gates"].append("OPS: %s" % {k: r.get("ok_gate") for k, r in ops.items()})
    tc = (st.get("text_cmp") or {}).get("ON")
    text_ok = bool(tc) and not tc["differ"] and tc["n"] >= 10
    if not text_ok:
        v["gates"].append("TEXT: %s" % (tc and tc["differ"]))
    kl = st.get("kld") or {}
    kv = {n: (r.get("ON") or {}).get("mean_kld") for n, r in kl.items()}
    kld_ok = bool(kv) and all(x is not None and x < 1e-6 for x in kv.values())
    if not kld_ok:
        v["gates"].append("KLD: %s" % kv)
    te = st.get("text_eng") or {}
    eng_ok = te.get("ON", {}).get("mmv", 0) > 0 and te.get("ON", {}).get("moe", 0) > 0 and all(
        te.get(a, {}).get(k, 0) == 0 for a in ("OFF", "BASE", "OFF_aa") for k in ENG)
    if not eng_ok:
        v["gates"].append("ENGAGEMENT: %s" % te)
    g = (st.get("gains") or {}).get("studio", {})
    v["exact"] = ops_ok and text_ok and kld_ok
    v["eng_ok"] = eng_ok
    v["kld_on"] = kv
    if g.get("ON_d0") is not None:
        aa = max(abs(g.get("OFF_aa_d0") or 0), abs(g.get("OFF_aa_chat") or 0))
        net = min(g["ON_d0"], g.get("ON_chat") if g.get("ON_chat") is not None else g["ON_d0"]) - aa
        v["gain_net_pct"] = round(net, 2)
    if not v["exact"] or not eng_ok:
        v["verdict"] = "FAIL" if (st.get("ops") and st.get("text_cmp") and st.get("kld")) else "INCONCLUSIVE"
    elif v.get("gain_net_pct") is None:
        v["verdict"] = "EXACT_NO_TIMING"
    else:
        v["verdict"] = "PROMOTE_LEG" if v["gain_net_pct"] >= 3 else "RIDER_LEG"
    return v


# ------------------------------------------------------------------ main
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", choices=("linux", "windows"), required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--budget-min", type=float, default=150)
    a = ap.parse_args()
    W = os.path.abspath(a.work); OUT = os.path.join(W, "out")
    for sub in ("out", "dl", "m", "bins"):
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    deadline = T0 + a.budget_min * 60
    st = {"tag": TAG, "os": a.os, "rounds": a.rounds, "void": [], "warn": [], "not_run": [], "diff_sha": DIFF_SHA,
          "models": ["%s@%s/%s" % (m[0], m[1], m[2]) for m in MODELS], "rows": []}

    def done(rc):
        st["elapsed_s"] = round(time.time() - T0)
        try:
            st["gains"] = gains(st.get("rows") or [])
            st["verdict"] = verdict(st)
        except Exception as ex:  # noqa: BLE001
            st["warn"].append("summary error %s" % ex)
        json.dump(st, open(os.path.join(OUT, "r277_status.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(OUT, "r277_log.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
        try:
            open(os.path.join(OUT, "SUMMARY277.md"), "w", encoding="utf-8").write(summarise(st))
        except Exception as ex:  # noqa: BLE001
            log("summarise failed", ex)
        log("done rc", rc, json.dumps(st.get("verdict")))
        return rc

    st["free_gb_start"] = round(shutil.disk_usage(W).free / 1e9, 1)
    mdir = os.path.join(W, "m", "ink")
    ready = {}

    def dl():
        res = [fetch(HF % (repo, rev, f), os.path.join(mdir, f), sha, size) for repo, rev, f, sha, size in MODELS]
        log("models", [m for _, m in res])
        ready["ink"] = all(ok for ok, _ in res)
    th = threading.Thread(target=dl, daemon=True); th.start()
    tc = vk_env(W)
    if tc is None:
        st["void"].append("vk toolchain"); return done(3)
    for variant in ("vk", "base"):
        S = prepare_source(W, st, variant)
        if S is None:
            return done(3)
        d = build(W, S, st, variant, tc)
        if d is None:
            return done(3)
        BINS[variant] = d
    r = subprocess.run([tool("OFF", "llama-server"), "--list-devices"], capture_output=True, text=True, env=bin_env("OFF"),
                       timeout=300, encoding="utf-8", errors="replace")
    devl = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if DEV in ln]
    st["devices"] = devl
    log("devices", devl)
    if not any("8060s" in x.lower() for x in devl):
        st["void"].append("no Radeon 8060S Vulkan device (%s)" % devl); return done(3)
    ops_phase(st, T0 + 0.45 * a.budget_min * 60)
    json.dump(st, open(os.path.join(OUT, "r277_status.json"), "w", encoding="utf-8"), indent=1)
    th.join()
    if not ready.get("ink"):
        st["void"].append("model download failed"); return done(3)
    mp = os.path.join(mdir, MODELS[0][2])
    tail = list(STUDIO[a.os]); st["argv_source"] = "studio (captured 2026-12-21, row 247 i12, --mmproj dropped)"
    # ---- argv probe: Studio's argv must load; else -c 131072 (recorded)
    pr = launch(mp, tail, "OFF", "probe_OFF", ["d0"])
    if pr.get("error"):
        i = tail.index("-c"); tail[i + 1] = "131072"
        st["argv_source"] += "; -c 1048576 failed to load (%s, oom=%s) -> -c 131072" % (pr.get("error"), pr.get("oom"))
        st["warn"].append("studio argv -c 1048576 did not load; -c 131072 used")
        pr = launch(mp, tail, "OFF", "probe2_OFF", ["d0"])
        if pr.get("error"):
            st["void"].append("server does not load with Studio argv (-c 131072 too)"); return done(3)
    st["studio_tail"] = tail
    dsp = [x.replace("@D:", mdir + os.sep) for x in DSPARK]
    # ---- A/A probe: 3 OFF launches d0
    aa = [launch(mp, tail, "OFF", "aa%d" % i, ["d0"]) for i in range(3)]
    v = [x["d0"]["tps"] for x in aa if x.get("d0", {}).get("tps")]
    spread = (max(v) - min(v)) / stt.median(v) * 100 if len(v) == 3 else None
    st["aa"] = {"d0_tps": v, "spread_pct": spread, "md5": sorted({x.get("d0", {}).get("md5") or "-" for x in aa})}
    st["badhost"] = badhost = spread is None or spread > 2.0
    log("A/A probe", json.dumps(st["aa"]), "BADHOST" if badhost else "ok")
    # ---- text exactness: OFF (ref), ON, OFF_aa, BASE
    texts = {arm: text_launch(mp, tail, arm) for arm in ("OFF", "ON", "OFF_aa", "BASE")}
    st["text_eng"] = {k: x["eng"] for k, x in texts.items()}
    st["text_err"] = {k: x.get("error") for k, x in texts.items() if x.get("error")}
    st["text_cmp"] = {arm: compare_text(texts["OFF"], texts[arm]) for arm in ("ON", "OFF_aa", "BASE")}
    log("text cmp", json.dumps({k: {kk: vv for kk, vv in c.items() if kk != "rows"} for k, c in st["text_cmp"].items()}))
    json.dump(st, open(os.path.join(OUT, "r277_status.json"), "w", encoding="utf-8"), indent=1)
    # ---- KLD vs OFF
    kld_phase(W, mp, st)
    json.dump(st, open(os.path.join(OUT, "r277_status.json"), "w", encoding="utf-8"), indent=1)
    if badhost:
        st["warn"].append("A/A d0 spread > 2%: timing still run, band widened by the measured A/A arm")
    # ---- timing matrix
    arms = ["OFF", "ON", "OFF_aa"]
    rows, est = [], None
    for rd in range(a.rounds):
        t_r = time.time()
        if est and time.time() + est > deadline:
            st["not_run"].append("timing rounds %d..%d (budget)" % (rd, a.rounds - 1)); break
        for cfg, tl in (("studio", tail), ("dspark", dsp)):
            for arm in orders(arms, rd):
                r = launch(mp, tl, arm, "%s_%s_r%d" % (cfg, arm, rd), ["d0", "chat"])
                r["cfg"] = cfg; r["round"] = rd
                rows.append(r)
        est = time.time() - t_r
        st["rows"] = rows
        json.dump(st, open(os.path.join(OUT, "r277_status.json"), "w", encoding="utf-8"), indent=1)
    st["rows"] = rows
    return done(0)


if __name__ == "__main__":
    sys.exit(main())
