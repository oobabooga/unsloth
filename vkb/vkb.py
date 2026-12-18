#!/usr/bin/env python3
"""vkb.py: AMD CI gfx1151 Vulkan bundle, rows 122 + 124 on one binary (Linux RADV / Windows AMD proprietary).

Source = unslothai/llama.cpp release source b13171-mix-8dc11a8 (r14, public release asset, sha256 checked) + combined.patch:
  row 122 (o1 r113 113-vk-cm1-magic-bias): GGML_VK_CM1_MAGIC_BIAS=0|1 overrides the cm1 int MMQ USE_MAGIC_BIAS spec constant
           (unset = per-driver choice: RADV 0, AMD proprietary 1). Also the RADV MMID item of plans/restart_ckpt_amdmmid_1219.md.
  row 124 (a2 r28 28-vk-situ): GGML_VK_SITU=1 fuses the packed SiTU activation chain after MUL_MAT_ID (unset = off).
Built on the runner (LunarG Vulkan SDK 1.4.363.1; MSVC on Windows, gcc on Linux). Public model only, anonymous HF; no token.

Phases (one process, all on Vulkan0, arms = env switches of the same binary):
  build     SDK + source + patch + cmake (model download runs in a thread meanwhile)
  ops       test-backend-ops test (MUL_MAT_ID / MUL_MAT nvfp4,q8_0 with GGML_VK_CM1_MAGIC_BIAS=0 then 1; SITU with GGML_VK_SITU=0 then 1)
            + test-backend-ops perf on the Inkling MMID shapes, bias 0 / 1
  logger    GGML_VK_PERF_LOGGER=1 llama-bench pp8192 -r 1 for off / 124 / 122 / 122+124 -> hitcheck.py (48 SITU SCALE per graph)
  ident     llama-server greedy (temp 0, top_k 1) on 3 prompts (2 full ub512 + partial, 1 full + partial, short) per arm, md5 vs off
  kld       llama-perplexity --kl-divergence vs the off arm (wiki, -c 512, 24 chunks)
  bench     logger off, interleaved rotated rounds of llama-bench -p 8192 -n 0 -r 2 (r111 argv) per arm; A/A band from aa vs off

  python -u vkb.py --work DIR --os linux|windows [--rounds 3] [--budget-min 140] [--bins DIR --model PATH (local dry run)]
Exit 0 = result written (out/vkb_status.json, out/SUMMARY.md); 3 = VOID gate failed.
"""
import argparse, hashlib, json, os, platform, re, shutil, statistics as stt, subprocess, sys, tarfile, threading, time
import urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
    os.environ.pop(k, None)
for k in [k for k in os.environ if k.startswith("GGML_VK_")]:
    os.environ.pop(k)
WIN = platform.system() == "Windows"
EXE = ".exe" if WIN else ""
SDKVER = "1.4.363.1"
TAG = "b13171-mix-8dc11a8"
SRC_URL = "https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG)
SRC_SHA = "cd9b359885455fa13430ecbcf5de399d946ed5b7b0596e3d15d38f9931a00ccd"
INK = "unsloth/Inkling-2-Mini-GGUF"
INKR = "8078d149286eec7193795413b9e0643da6d11fa1"
MODEL = ("Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3", 17629760736)
PP, UB, B = 8192, 512, 2048
TARGETS = ["llama-server", "llama-bench", "llama-perplexity", "test-backend-ops"]
B122, S124 = "GGML_VK_CM1_MAGIC_BIAS", "GGML_VK_SITU"
ARMS = {"off": {}, "aa": {}, "122": {B122: "1"}, "124": {S124: "1"}, "122+124": {B122: "1", S124: "1"},
        "122r": {B122: "0"}}  # 122r (bias forced 0) only on Windows, where 1 is already the driver default
LOGGER_ARMS = ["off", "124", "122", "122+124"]
NEED_START_GB = 45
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
    """Download with sha256 (streaming) and retries; resumes are not used so the hash covers the whole file."""
    if os.path.exists(dest + ".ok"):
        return True, "have %s" % os.path.basename(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    last = ""
    for attempt in range(6):
        try:
            h = hashlib.sha256(); n = 0; t = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})  # lunarg 403s the urllib agent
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
    return env, ["-DVulkan_LIBRARY=" + os.path.join(X, "lib", "VulkanLoader", "lib", "libvulkan.so") if os.path.exists(
        os.path.join(X, "lib", "VulkanLoader", "lib", "libvulkan.so")) else "-DVulkan_LIBRARY=" + os.path.join(X, "lib", "libvulkan.so"),
                 "-DVulkan_INCLUDE_DIR=" + os.path.join(X, "include"), "-DCMAKE_PREFIX_PATH=" + X,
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
    pf = os.path.join(HERE, "combined.patch")
    st["patch_sha256"] = hashlib.sha256(open(pf, "rb").read()).hexdigest()
    rc = run(["git", "-C", S, "apply", "--check", pf], os.path.join(OUT, "patch.log"))
    rc = rc or run(["git", "-C", S, "apply", pf], os.path.join(OUT, "patch.log"))
    if rc:
        st["void"].append("combined.patch does not apply (patch.log)"); return None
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


def bench_rows(path):
    rows = []
    for ln in open(path, encoding="utf-8", errors="replace"):
        ln = ln.strip()
        if ln.startswith("{"):
            try:
                rows.append(json.loads(ln))
            except ValueError:
                pass
    return rows


def http(url, body=None, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def bench_common(model, osn):
    c = ["-m", model, "-n", "0", "-fa", "on", "-ngl", "99", "-b", str(B), "-ub", str(UB), "-dev", "Vulkan0", "-o", "jsonl"]
    return c + (["-t", "2"] if osn == "windows" else [])


# ------------------------------------------------------------------ phases
def ops_phase(d, st):
    res = {}
    cases = [("122", B122, "MUL_MAT_ID", "type_a=(nvfp4|q8_0)"), ("122", B122, "MUL_MAT", "type_a=(nvfp4|q8_0)"),
             ("124", S124, "SITU", None)]
    for row, var, op, pf in cases:
        for v in ("0", "1"):
            key = "%s_%s_%s=%s" % (row, op, var, v)
            f = os.path.join(OUT, "ops_%s_%s_%s.txt" % (row, op, v))
            cmd = [tool(d, "test-backend-ops"), "test", "-b", "Vulkan0", "-o", op] + (["-p", pf] if pf else [])
            t = time.time()
            rc = run(cmd, f, env=arm_env(d, "off", {var: v}), timeout=2400)
            txt = open(f, encoding="utf-8", errors="replace").read()
            m = re.findall(r"(\d+)/(\d+) tests passed", txt)
            fails = [ln.strip() for ln in txt.splitlines() if "FAIL" in ln and "[" in ln]
            eng = [ln.strip() for ln in txt.splitlines() if "GGML_VK_CM1_MAGIC_BIAS" in ln][:2]
            unsup = [ln for ln in txt.splitlines() if "not supported [" in ln]
            ink = [ln.strip() for ln in txt.splitlines() if ("m=2304,n=512" in ln or "SITU(" in ln) and "[" in ln]
            r = {"rc": rc, "passed": [list(map(int, x)) for x in m], "n_fail": len(fails), "fails": fails[:20], "sec": round(time.time() - t),
                 "n_not_supported": len(unsup), "target_cases": [x[:160] for x in ink][:16],
                 "target_ok": sum(1 for x in ink if "OK" in x), "target_unsupported": sum(1 for x in ink if "not supported" in x),
                 "engagement_line": eng, "ok": rc == 0 and bool(m) and all(a == b and b > 0 for a, b in map(lambda x: map(int, x), m))}
            res[key] = r
            if r["target_unsupported"] or not r["target_ok"]:
                r["ok"] = False  # a vacuous pass (target shapes skipped) is no pass
            log("ops", key, json.dumps({k: r[k] for k in ("rc", "passed", "n_fail", "n_not_supported", "target_ok", "target_unsupported", "sec", "ok")}))
    # micro perf: Inkling MMID shapes (n_mats=128), bias 0 / 1
    for v in ("0", "1"):
        f = os.path.join(OUT, "perf_mmid_bias%s.txt" % v)
        rc = run([tool(d, "test-backend-ops"), "perf", "-b", "Vulkan0", "-o", "MUL_MAT_ID", "-p", "n_mats=128,n_used=8.*m=2304,n=512"],
                 f, env=arm_env(d, "off", {B122: v}), timeout=1200)
        lines = [ln.strip() for ln in open(f, encoding="utf-8", errors="replace") if "us/run" in ln]
        res["perf_mmid_bias%s" % v] = {"rc": rc, "lines": lines}
        log("perf mmid bias", v, "rc=%d" % rc, " | ".join(lines)[:600])
    st["ops"] = res


MMID_RE = re.compile(r"^(MUL_MAT_ID (?:nvfp4|q8_0) m=2304 n=8 k=(?:2304|1152) n_expert=128 batch=512): (\d+) x ([0-9.]+) us = ([0-9.]+) us", re.M)
OP_RE = re.compile(r"^(.+?): (\d+) x [0-9.]+ us = ([0-9.]+) us", re.M)


def logger_summary(path):
    txt = open(path, encoding="utf-8", errors="replace").read()
    blocks = txt.split("Vulkan Timings:")[1:]
    full = []
    for part in blocks:
        part = part.split("Total time:")[0]
        mm = MMID_RE.findall(part)
        if mm:
            full.append(part)
    situ = [sum(int(n) for op, n, us in OP_RE.findall(p) if op.strip() == "SITU SCALE") for p in full]
    mmid = {}
    for p in full:
        for name, n, avg, tot in MMID_RE.findall(p):
            a = mmid.setdefault(name, [0, 0.0]); a[0] += int(n); a[1] += float(tot)
    return {"full_graphs": len(full), "situ_per_graph": sorted(set(situ)), "situ_total": sum(situ),
            "mmid_avg_us": {k: round(v[1] / v[0], 1) for k, v in mmid.items() if v[0]}}


def logger_phase(d, model, osn, st):
    res = {}
    for arm in LOGGER_ARMS:
        jo, je = os.path.join(OUT, "log_%s.jsonl" % arm.replace("+", "_")), os.path.join(OUT, "log_%s.err.log" % arm.replace("+", "_"))
        t = time.time()
        with open(jo, "wb") as fo, open(je, "wb") as fe:
            rc = subprocess.call([tool(d, "llama-bench")] + bench_common(model, osn) + ["-p", str(PP), "-r", "1"], stdout=fo, stderr=fe,
                                 env=arm_env(d, arm, {"GGML_VK_PERF_LOGGER": "1"}), timeout=1800)
        s = logger_summary(je)
        err = open(je, encoding="utf-8", errors="replace").read()
        s.update(rc=rc, sec=round(time.time() - t), bias_line=[ln for ln in err.splitlines() if "GGML_VK_CM1_MAGIC_BIAS" in ln][:1])
        rows = bench_rows(jo)
        s["avg_ts_logger_on"] = rows[0].get("avg_ts") if rows else None
        res[arm] = s
        log("logger", arm, json.dumps(s))
    hc = {}
    off = os.path.join(OUT, "log_off.err.log")
    for arm in ("124", "122+124"):
        on = os.path.join(OUT, "log_%s.err.log" % arm.replace("+", "_"))
        r = subprocess.run([sys.executable, "-I", os.path.join(HERE, "hitcheck.py"), off, on], capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
        hc[arm] = {"rc": r.returncode, "out": (r.stdout + r.stderr)[-1500:]}
        log("hitcheck off vs", arm, "rc=%d" % r.returncode, hc[arm]["out"].strip()[-400:])
    st["logger"] = res
    st["hitcheck"] = hc


PROMPT0 = "The history of the lighthouse on the northern cape begins in 1821, when"


def ident_phase(d, model, arms, osn, st):
    wiki = open(os.path.join(HERE, "wiki.test.raw"), encoding="utf-8").read()
    prompts = [("p1_2full_partial", wiki[:5600] + "\n\nIn one paragraph, the text above says that"),
               ("p2_1full_partial", wiki[6000:9200] + "\n\nThe main point of this passage is"), ("p3_short", PROMPT0)]
    res = {}
    for arm in arms:
        lf = os.path.join(OUT, "srv_%s.log" % arm.replace("+", "_"))
        port = 18731
        cmd = [tool(d, "llama-server"), "-m", model, "-ngl", "99", "-fa", "on", "-c", "8192", "-b", str(B), "-ub", str(UB),
               "--device", "Vulkan0", "-np", "1", "--host", "127.0.0.1", "--port", str(port)] + (["--threads", "2"] if osn == "windows" else [])
        f = open(lf, "w", encoding="utf-8", errors="replace"); f.write("$ %s\n" % " ".join(cmd)); f.flush()
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=arm_env(d, arm))
        row = {}
        try:
            t = time.time(); ok = False
            while time.time() - t < 900 and p.poll() is None:
                try:
                    if http("http://127.0.0.1:%d/health" % port, timeout=5).get("status") == "ok":
                        ok = True; break
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(2)
            if not ok:
                row["error"] = "server not healthy rc=%s" % p.poll()
            else:
                for tag, pr in prompts:
                    try:
                        r = http("http://127.0.0.1:%d/completion" % port, {"prompt": pr, "n_predict": 64, "temperature": 0, "top_k": 1,
                                                                           "seed": 1, "cache_prompt": False})
                    except urllib.error.HTTPError as e:
                        row[tag + "_error"] = "HTTP %s %s" % (e.code, e.read()[:300]); continue
                    tm = r.get("timings", {})
                    row[tag] = {"md5": hashlib.md5(r["content"].encode("utf-8")).hexdigest(), "prompt_n": tm.get("prompt_n"),
                                "n": tm.get("predicted_n"), "head": r["content"][:120]}
        except Exception as e:  # noqa: BLE001
            row["error"] = "%s: %s" % (type(e).__name__, e)
        finally:
            try:
                p.terminate(); p.wait(60)
            except Exception:  # noqa: BLE001
                p.kill()
            f.close()
        res[arm] = row
        log("ident", arm, json.dumps({k: (v["md5"][:8], v["prompt_n"]) if isinstance(v, dict) else v for k, v in row.items()}))
    ref = res.get("off", {})
    for arm, row in res.items():
        row["identical_to_off"] = all(isinstance(ref.get(k), dict) and isinstance(row.get(k), dict) and row[k]["md5"] == ref[k]["md5"]
                                      for k, _ in prompts)
    st["ident"] = res


def kld_phase(W, d, model, arms, st):
    wiki = os.path.join(HERE, "wiki.test.raw")
    base_f = os.path.join(W, "kld_base.bin")
    common = ["-m", model, "-ngl", "99", "-fa", "on", "-dev", "Vulkan0", "-f", wiki, "-c", "512", "-b", "512", "-ub", "512", "--chunks", "24"]
    res = {}
    rc = run([tool(d, "llama-perplexity")] + common + ["--kl-divergence-base", base_f], os.path.join(OUT, "kld_off_base.log"),
             env=arm_env(d, "off"), timeout=1800)
    if rc:
        st["kld"] = {"error": "base rc=%d" % rc}; log("kld base rc", rc); return
    for arm in arms:
        if arm == "off":
            continue
        lf = os.path.join(OUT, "kld_%s.log" % arm.replace("+", "_"))
        rc = run([tool(d, "llama-perplexity")] + common + ["--kl-divergence-base", base_f, "--kl-divergence"], lf,
                 env=arm_env(d, arm), timeout=1800)
        txt = open(lf, encoding="utf-8", errors="replace").read()
        keep = [ln.strip() for ln in txt.splitlines() if ln.startswith(("Maximum KLD", "Same top p", "Mean PPL(Q)", "Mean    KLD",
                                                                          "99.9%   KLD", "Mean PPL(base)", "RMS"))]
        mk = re.search(r"^Mean\s+KLD:\s+([-0-9.e]+)", txt, re.M)
        mx = re.search(r"^Maximum KLD:\s+([-0-9.e]+)", txt, re.M)
        tp = re.search(r"^Same top p:\s+([0-9.]+)", txt, re.M)
        res[arm] = {"rc": rc, "mean_kld": float(mk.group(1)) if mk else None, "max_kld": float(mx.group(1)) if mx else None,
                    "same_top_p": float(tp.group(1)) if tp else None, "lines": keep}
        log("kld", arm, json.dumps({k: res[arm][k] for k in ("rc", "mean_kld", "max_kld", "same_top_p")}))
    try:
        os.remove(base_f)
    except OSError:
        pass
    st["kld"] = res


def bench_phase(d, model, arms, osn, rounds, deadline, st):
    rows = []
    per_proc_s = None
    for rd in range(rounds):
        need = (per_proc_s or 75) * len(arms) + 60
        if rd >= 3 and time.time() + need > deadline:
            st["warn"].append("bench: stopped after %d rounds (budget)" % rd); break
        if rd < 3 and time.time() + need > deadline:
            st["warn"].append("bench: round %d started past the soft budget" % rd)
        order = arms[rd % len(arms):] + arms[:rd % len(arms)]
        if rd % 2:
            order = order[::-1]
        for arm in order:
            jo = os.path.join(OUT, "bench_%s_r%d.jsonl" % (arm.replace("+", "_"), rd))
            je = jo.replace(".jsonl", ".err.log")
            t = time.time()
            with open(jo, "wb") as fo, open(je, "wb") as fe:
                try:
                    rc = subprocess.call([tool(d, "llama-bench")] + bench_common(model, osn) + ["-p", str(PP), "-r", "2"], stdout=fo,
                                         stderr=fe, env=arm_env(d, arm), timeout=1200)
                except subprocess.TimeoutExpired:
                    rc = "timeout"
            sec = time.time() - t
            per_proc_s = sec if per_proc_s is None else max(per_proc_s, sec)
            br = bench_rows(jo)
            r = br[0] if br else {}
            row = {"round": rd, "arm": arm, "rc": rc, "sec": round(sec, 1), "avg_ts": r.get("avg_ts"), "samples_ts": r.get("samples_ts"),
                   "backends": r.get("backends"), "n_prompt": r.get("n_prompt")}
            rows.append(row)
            log("bench r%d %-8s rc=%s %.0fs avg_ts=%s samples=%s" % (rd, arm, rc, sec, row["avg_ts"], row["samples_ts"]))
    st["bench_rows"] = rows
    # per round ratio vs off in the same round; A/A band from aa
    by = {}
    for r in rows:
        if r["rc"] == 0 and r["avg_ts"]:
            by.setdefault(r["round"], {})[r["arm"]] = r["avg_ts"]
    ratios = {a: [v[a] / v["off"] for v in by.values() if "off" in v and a in v] for a in arms if a != "off"}
    aa = ratios.get("aa", [])
    band = max(abs(x - 1) for x in aa) if aa else None
    offs = [r["avg_ts"] for r in rows if r["arm"] == "off" and r["avg_ts"]]
    res = {"rounds_done": len(by), "aa_ratios": [round(x, 4) for x in aa], "aa_band": round(band, 4) if band is not None else None,
           "off_tps": [round(x, 1) for x in offs], "arms": {}}
    for a in arms:
        v = [r["avg_ts"] for r in rows if r["arm"] == a and r["avg_ts"]]
        e = {"tps_median": round(stt.median(v), 1) if v else None, "tps": [round(x, 1) for x in v]}
        if a in ratios and ratios[a]:
            med = stt.median(ratios[a]); e["ratio_vs_off"] = [round(x, 4) for x in ratios[a]]; e["delta_median"] = round(med - 1, 4)
            if band is not None:
                e["beyond_aa_band"] = abs(med - 1) > band
        res["arms"][a] = e
    st["bench"] = res
    if band is not None and band > 0.02:
        st["warn"].append("A/A band %.1f%% > 2%%: speed deltas inside it are no result" % (100 * band))


# ------------------------------------------------------------------ main
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--os", choices=("linux", "windows"), required=True)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--budget-min", type=float, default=140)
    ap.add_argument("--bins", default=None, help="dry run: prebuilt bin dir (skips build)")
    ap.add_argument("--model", default=None, help="dry run: local model path (skips download, relaxes the device gate)")
    ap.add_argument("--phases", default="ops,logger,ident,kld,bench")
    ap.add_argument("--vk-visible", default=None, help="dry run on lavapipe: GGML_VK_VISIBLE_DEVICES value")
    a = ap.parse_args()
    if a.vk_visible is not None:
        os.environ["GGML_VK_VISIBLE_DEVICES"] = a.vk_visible
    W = os.path.abspath(a.work)
    OUT = os.path.join(W, "out")
    for sub in ("out", "dl", "m", "bins", "build"):  # every output folder first
        os.makedirs(os.path.join(W, sub), exist_ok=True)
    deadline = T0 + a.budget_min * 60
    arms = ["off", "aa", "122", "124", "122+124"] + (["122r"] if a.os == "windows" else [])
    st = {"tag": TAG, "os": a.os, "arms": {k: ARMS[k] for k in arms}, "void": [], "warn": [], "model": "%s@%s/%s" % (INK, INKR, MODEL[0])}

    def done(rc):
        st["elapsed_s"] = round(time.time() - T0)
        st["verdict"] = "VOID" if st["void"] else ("OK" if not st["warn"] else "OK_WITH_WARNINGS")
        json.dump(st, open(os.path.join(OUT, "vkb_status.json"), "w", encoding="utf-8"), indent=1)
        open(os.path.join(OUT, "SUMMARY.md"), "w", encoding="utf-8").write(summary(st))
        open(os.path.join(OUT, "vkb_log.txt"), "w", encoding="utf-8").write("\n".join(LOGL) + "\n")
        log("VERDICT", st["verdict"], st["void"], st["warn"])
        return rc

    fg = free_gb(W)
    st["free_gb_start"] = round(fg, 1)
    log("free disk %.1f GB at %s" % (fg, W))
    if not a.model and fg < NEED_START_GB:
        st["void"].append("free disk %.1f GB < %d GB before downloads" % (fg, NEED_START_GB)); return done(3)
    # model download in a thread (public, anonymous; sha256 = LFS oid)
    model = a.model or os.path.join(W, "m", MODEL[0])
    mres = {}

    def dl_model():
        mres["r"] = fetch("https://huggingface.co/%s/resolve/%s/%s" % (INK, INKR, MODEL[0]), model, MODEL[1], MODEL[2])
    th = None
    if not a.model:
        th = threading.Thread(target=dl_model, daemon=True); th.start()
    d = a.bins or build(W, st)
    if d is None:
        return done(3)
    r = subprocess.run([tool(d, "llama-server"), "--list-devices"], capture_output=True, text=True, env=arm_env(d, "off"), timeout=300,
                       encoding="utf-8", errors="replace")
    devl = [ln.strip() for ln in (r.stdout + r.stderr).splitlines() if "Vulkan" in ln]
    st["device_lines"] = devl
    open(os.path.join(OUT, "devices.txt"), "w", encoding="utf-8").write(r.stdout + r.stderr)
    log("devices", devl)
    if not any("Vulkan0" in ln for ln in devl):
        st["void"].append("no Vulkan0 device: %s" % devl); return done(3)
    if not a.model and not any(("8060s" in ln.lower() or "gfx1151" in ln.lower()) for ln in devl if "Vulkan0" in ln):
        st["void"].append("Vulkan0 is not a Radeon 8060S: %s" % devl); return done(3)
    ph = set(a.phases.split(","))
    if "ops" in ph:
        ops_phase(d, st)
    if th is not None:
        th.join()
        ok, msg = mres["r"]; log("model", msg)
        if not ok:
            st["void"].append("model: " + msg); return done(3)
    st["free_gb_after_model"] = round(free_gb(W), 1)
    if "logger" in ph:
        logger_phase(d, model, a.os, st)
    if "ident" in ph:
        ident_phase(d, model, arms, a.os, st)
    if "kld" in ph:
        kld_phase(W, d, model, arms, st)
    gates(st, arms)
    if "bench" in ph:
        bench_phase(d, model, arms, a.os, a.rounds, deadline, st)
    return done(0)


def gates(st, arms):
    """Correctness before any speed claim: op tests, engagement, greedy identity, KLD. Recorded per member."""
    g = {}
    ops = st.get("ops", {})
    g["ops_122"] = all(v.get("ok") for k, v in ops.items() if k.startswith("122_")) if ops else None
    g["ops_124"] = all(v.get("ok") for k, v in ops.items() if k.startswith("124_")) if ops else None
    lg = st.get("logger", {})
    if lg:
        g["eng_124"] = st.get("hitcheck", {}).get("124", {}).get("rc") == 0 and lg.get("124", {}).get("situ_per_graph") == [48]
        g["eng_122+124"] = st.get("hitcheck", {}).get("122+124", {}).get("rc") == 0 and lg.get("122+124", {}).get("situ_per_graph") == [48]
        g["eng_off_zero_situ"] = lg.get("off", {}).get("situ_total") == 0 and lg.get("off", {}).get("full_graphs", 0) > 0
        g["eng_122_line"] = bool(lg.get("122", {}).get("bias_line")) and bool(lg.get("122+124", {}).get("bias_line"))
    idt = st.get("ident", {})
    for a in arms:
        if a != "off" and idt:
            g["ident_" + a] = bool(idt.get(a, {}).get("identical_to_off")) and not idt.get("off", {}).get("error")
    kl = st.get("kld", {})
    aa_k = (kl.get("aa") or {}).get("mean_kld") if isinstance(kl, dict) else None
    for a in arms:
        if a not in ("off",) and isinstance(kl, dict) and isinstance(kl.get(a), dict):
            mk = kl[a].get("mean_kld")
            # pass = within the A/A KLD (deterministic driver: 0) plus 1e-4 absolute slack
            g["kld_" + a] = mk is not None and kl[a].get("rc") == 0 and mk <= max(aa_k or 0.0, 0.0) + 1e-4
    st["gates"] = g
    bad = [k for k, v in g.items() if v is False]
    if bad:
        st["warn"].append("correctness/engagement gates failed: %s (no speed claim for the affected members)" % bad)
    log("gates", json.dumps(g))


def summary(st):
    L = ["# vkb %s gfx1151 Vulkan: rows 122 (GGML_VK_CM1_MAGIC_BIAS) + 124 (GGML_VK_SITU), Inkling-2-Mini UD-Q4_K_XL (%s + combined.patch)"
         % (st["os"], st["tag"]), "", "verdict: %s  void=%s  warn=%s" % (st.get("verdict"), st["void"], st["warn"]),
         "device: %s" % "; ".join(st.get("device_lines", [])[:2]), "patch sha256: %s  build %ss" % (st.get("patch_sha256"), st.get("build_s")), ""]
    if "gates" in st:
        L += ["## Gates (before speed)", "", "    " + json.dumps(st["gates"]), ""]
    if "ops" in st:
        L += ["## test-backend-ops", "", "| case | rc | passed | fails | not supported | target cases OK / unsupported | ok |", "|---|---|---|---|---|---|---|"]
        for k, v in st["ops"].items():
            if "passed" in v:
                L.append("| %s | %s | %s | %s | %s | %s / %s | %s |" % (k, v["rc"], v["passed"], v["n_fail"], v["n_not_supported"],
                                                                v["target_ok"], v["target_unsupported"], v["ok"]))
        for v in ("0", "1"):
            p = st["ops"].get("perf_mmid_bias%s" % v)
            if p:
                L += ["", "perf MMID bias %s:" % v] + ["    " + x for x in p["lines"]]
        L.append("")
    if "logger" in st:
        L += ["## Perf logger engagement (llama-bench pp8192 -r 1, GGML_VK_PERF_LOGGER=1)", "",
              "| arm | full graphs | SITU SCALE per graph | SITU total | bias line | MMID avg us | tok/s (logger on) |", "|---|---|---|---|---|---|---|"]
        for k, v in st["logger"].items():
            L.append("| %s | %s | %s | %s | %s | %s | %s |" % (k, v["full_graphs"], v["situ_per_graph"], v["situ_total"], v["bias_line"],
                                                             v["mmid_avg_us"], v.get("avg_ts_logger_on")))
        for k, v in st.get("hitcheck", {}).items():
            L.append("\nhitcheck off vs %s: rc=%s\n    %s" % (k, v["rc"], v["out"].strip().replace("\n", "\n    ")))
        L.append("")
    if "ident" in st:
        L += ["## Greedy identity vs off (llama-server, temp 0, 64 tokens)", ""]
        for k, v in st["ident"].items():
            L.append("- %s: identical=%s %s" % (k, v.get("identical_to_off"), {t: (x["md5"][:8], x["prompt_n"]) for t, x in v.items() if isinstance(x, dict)} or v.get("error")))
        L.append("")
    if "kld" in st:
        L += ["## KLD vs off (llama-perplexity, wiki, c512 x 24 chunks)", ""]
        for k, v in st["kld"].items():
            L.append("- %s: %s" % (k, v if isinstance(v, str) else {x: v[x] for x in ("rc", "mean_kld", "max_kld", "same_top_p")}))
        L.append("")
    if "bench" in st:
        b = st["bench"]
        L += ["## llama-bench pp8192 (logger off, rotated rounds, -r 2 per process)", "",
              "rounds %s; A/A aa/off per round %s; band %s" % (b["rounds_done"], b["aa_ratios"], b["aa_band"]), "",
              "| arm | median tok/s | per round | ratio vs off per round | median delta | beyond A/A band |", "|---|---|---|---|---|---|"]
        for k, v in b["arms"].items():
            L.append("| %s | %s | %s | %s | %s | %s |" % (k, v["tps_median"], v["tps"], v.get("ratio_vs_off"),
                                                       "%+.2f%%" % (100 * v["delta_median"]) if v.get("delta_median") is not None else "",
                                                       v.get("beyond_aa_band")))
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
