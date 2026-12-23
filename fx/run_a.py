#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_a.py --work DIR: four correctness fixes on the published source of b13559-mix-79559e3, gfx1151, ROCm + Vulkan in one build.
Rule (written before the run): a fix PASSES only if its new test FAILS on the base build and passes on the fixed build, the op tests of the touched
operators have no failure on the fixed build, and the speed cells lie inside max(1%, spread of the base against itself). Base not failing = VOID."""
import argparse, concurrent.futures as cf, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=4); a = ap.parse_args()
W = a.work; O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x): print("%6.0f" % (time.time() - T0), *x, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13559-mix-79559e3"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "6800cdf702e20f750820c6efc9139dcbd7baa1f7207671100162f43aa5646005")
GGUF = ("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4")
SDK = ("https://sdk.lunarg.com/sdk/download/1.4.370.0/linux/vulkansdk-linux-x86_64-1.4.370.0.tar.xz",)
def fetch(u, sha=None):
    d = W + "/dl/" + u.rsplit("/", 1)[1]; os.makedirs(W + "/dl", exist_ok=True)
    for i in range(8):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, open(d, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""): o.write(b); h.update(b)
            if sha in (None, h.hexdigest()): log("fetched", os.path.basename(d)); return d
        except Exception as e: log("retry", repr(e)[:200]); time.sleep(10)
    raise SystemExit("DL_FAIL " + u)
def run(c, name, env=None, t=3000):
    a0 = time.time()
    try: p = subprocess.run(c if isinstance(c, list) else ["bash", "-o", "pipefail", "-c", c], capture_output=True, text=True, errors="replace", env=dict(os.environ, **(env or {})), timeout=t); o, rc = p.stdout + "\n--- stderr\n" + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e: o, rc = "TIMEOUT " + str(e.stdout)[-3000:], -99
    open(O + "/" + name + ".log", "w").write("rc %d\n" % rc + o); log(name, "rc", rc, "%.0f s" % (time.time() - a0)); return rc, o
def pick(o, *p): return [l.strip()[:260] for l in o.splitlines() if any(x in l for x in p)]
def die(what, o): R["error"] = what + " " + ("\n".join(pick(o, "error:", "Error"))[:2500] or o[-1500:]); save(); log(R["error"]); sys.exit(3)
ex = cf.ThreadPoolExecutor(3); f = [ex.submit(fetch, *SRC), ex.submit(fetch, *GGUF), ex.submit(fetch, *SDK)]
os.makedirs(S, exist_ok=True); os.makedirs(W + "/vksdk", exist_ok=True)
rc, o = run("tar xzf %s -C %s --strip-components=1 && cd %s && git init -q && git apply %s/tests_79.patch" % (f[0].result(), S, S, H), "unpack")
if rc: die("unpack", o)
cm = open(S + "/tests/CMakeLists.txt").read()   # the release archive leaves some test sources out
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
PATH = os.environ["PATH"]
if not (shutil.which("cmake") and shutil.which("ninja")): run("python3 -m venv %s/vb && %s/vb/bin/python -m pip install -q cmake ninja" % (W, W), "pip_cmake"); PATH = W + "/vb/bin:" + PATH
os.environ["PATH"] = PATH
run("tar xJf %s -C %s/vksdk --strip-components=1" % (f[2].result(), W), "sdk"); X = W + "/vksdk/x86_64"
rc, o = run("ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null || ls %s/lib/libvulkan.so* 2>/dev/null | head -1" % X, "vkloader"); VL = [l for l in o.splitlines() if "libvulkan" in l][0]
if all(os.path.exists("/opt/rocm/lib/" + x) for x in ("llvm/bin/clang++", "cmake/hip/hip-config.cmake", "cmake/hipblas/hipblas-config.cmake")): RO = "/opt/rocm"
else:
    rc, o = run("python3 -m venv {0}/vr && {0}/vr/bin/python -m pip install -q --upgrade pip && {0}/vr/bin/python -m pip install -q --index-url https://repo.amd.com/rocm/whl/gfx1151/ 'rocm[libraries,devel]' && export PATH={0}/vr/bin:$PATH && (rocm-sdk init || true) && echo ROOT=$(rocm-sdk path --root)".format(W), "rocm_wheels", None, 2400)
    m = re.findall(r"ROOT=(\S+)", o)
    if not m: die("rocm wheels", o)
    RO = m[0]; dl = subprocess.run("find %s -name ocml.bc | head -1" % RO, shell=True, capture_output=True, text=True).stdout.strip()
    if dl: os.environ["HIP_DEVICE_LIB_PATH"] = os.path.dirname(dl)
os.environ.update(HIP_PATH=RO, ROCM_PATH=RO, HIP_PLATFORM="amd", PATH="%s/bin:%s/lib/llvm/bin:%s" % (RO, RO, PATH)); R["rocm"] = RO
C = RO + "/lib/llvm/bin/clang"
FL = ("-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON "
      "-DGGML_OPENMP=OFF -DLLAMA_WERROR=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DLLAMA_BUILD_NUMBER=13559 -DLLAMA_BUILD_COMMIT=r233 "
      "-DCMAKE_C_COMPILER={C} -DCMAKE_CXX_COMPILER={C}++ -DCMAKE_HIP_COMPILER={C}++ '-DCMAKE_PREFIX_PATH={RO};{X}' -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=OFF "
      "-DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR={X}/include -DVulkan_LIBRARY={VL} -DVulkan_GLSLC_EXECUTABLE={X}/bin/glslc").format(C=C, RO=RO, X=X, VL=VL)
rc, o = run("cmake -S %s -B %s -G Ninja %s" % (S, B, FL), "cmake")
if rc: die("cmake", o)
TG = "test-backend-ops test-alloc test-flash-attn-causal llama-bench"
rc, o = run("nice -n 5 cmake --build %s -j $(nproc) --target %s" % (B, TG), "build_base", None, 5400)
if rc: die("build base", o)
shutil.copytree(B + "/bin", W + "/bin_base", symlinks=True)
rc, o = run("cd %s && git apply %s/fixes_79.patch && nice -n 5 cmake --build %s -j $(nproc) --target %s" % (S, H, B, TG), "build_fix", None, 5400)
if rc: die("build fix", o)
ARM = {"base": W + "/bin_base", "fix": B + "/bin"}; NOVK = {"GGML_VK_VISIBLE_DEVICES": ""}; NOHIP = {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}
def env(d, **k): return dict({"LD_LIBRARY_PATH": d + ":" + RO + "/lib"}, **k)
for arm, d in ARM.items():
    rc, o = run([d + "/test-flash-attn-causal"], "causal_rocm_" + arm, env(d, GGML_CUDA_FA_WMMA_256="1", **NOVK), 1800); R["causal_rocm_" + arm] = [rc] + pick(o, " run, ") + pick(o, "later tokens")[:40]
    rc, o = run([d + "/test-flash-attn-causal"], "causal_vulkan_" + arm, env(d, **NOHIP), 1800); R["causal_vulkan_" + arm] = [rc] + pick(o, " run, ") + pick(o, "later tokens")[:10]
    rc, o = run([d + "/test-alloc"], "alloc_" + arm, env(d, **dict(NOVK, **NOHIP)), 600); R["alloc_" + arm] = [rc] + pick(o, "GGML_ASSERT", "FAIL")[:4] + o.splitlines()[-4:]
    log(arm, [R[k + arm][:2] for k in ("causal_rocm_", "causal_vulkan_", "alloc_")])
    for be, ops in (("Vulkan0", ("SOFT_MAX", "ADD_RMS_NORM", "RMS_NORM", "RMS_NORM_MUL_ADD", "ADD", "FLASH_ATTN_EXT")), ("ROCm0", ("SOFT_MAX", "ADD_RMS_NORM", "FLASH_ATTN_EXT"))):
        for op in ops:
            if arm == "base" and op in ("RMS_NORM", "RMS_NORM_MUL_ADD", "ADD"): continue
            k = "ops_%s_%s_%s" % (be, op, arm)
            rc, o = run([d + "/test-backend-ops", "test", "-b", be, "-o", op], k, env(d, **(NOHIP if be == "Vulkan0" else NOVK)), 2400)
            R[k] = [rc] + pick(o, "tests passed") + pick(o, "FAIL")[:6]; log(R[k][:3])
    save()
q = f[1].result(); V = {}; AR = [("base", "base"), ("fix", "fix"), ("base_aa", "base")]
for r in range(a.rounds):
    for tag, arm in AR[r % 3:] + AR[:r % 3]:
        d = ARM[arm]
        for be, e, dev in (("vulkan", NOHIP, "Vulkan0"), ("rocm", dict(NOVK, GGML_CUDA_FA_WMMA_256="1"), "ROCm0")):
            for nm, ar in (("ub512", ["-p", "2048", "-n", "64", "-ub", "512"]), ("ub16", ["-p", "256", "-n", "0", "-b", "16", "-ub", "16"])):
                rc, o = run([d + "/llama-bench", "-m", q, "-ngl", "99", "-fa", "1", "-r", "2", "-o", "jsonl", "-dev", dev] + ar, "bench_%s_%s_%s_%d" % (be, nm, tag, r), env(d, **e), 1200)
                for l in o.splitlines():
                    if l.startswith("{"): j = json.loads(l); V.setdefault("%s %s %s" % (be, nm, "tg" if j["n_gen"] else "pp"), {}).setdefault(tag, []).append(j["avg_ts"])
    R["bench"] = {k: {x: [round(z, 2) for z in y] for x, y in v.items()} for k, v in V.items()}; save()
def bad(k): return k not in R or R[k][0] != 0
def judge(base, *fix): return "VOID" if not bad(base) else "FAIL" if any(bad(x) for x in fix) else "PASS"
J = {"301 attention": judge("causal_rocm_base", "causal_rocm_fix", "ops_ROCm0_FLASH_ATTN_EXT_fix"), "vulkan softmax": judge("ops_Vulkan0_SOFT_MAX_base", "ops_Vulkan0_SOFT_MAX_fix"), "allocator": judge("alloc_base", "alloc_fix"),
     "vulkan add + norm": judge("ops_Vulkan0_ADD_RMS_NORM_base", *["ops_Vulkan0_%s_fix" % x for x in ("ADD_RMS_NORM", "RMS_NORM", "RMS_NORM_MUL_ADD", "ADD")])}
for k, v in V.items():
    m = {x: statistics.median(y) for x, y in v.items()}; aa = abs(m["base_aa"] / m["base"] - 1); rat = m["fix"] / statistics.median(v["base"] + v["base_aa"]) - 1
    J["speed " + k] = "%s: fix %+.2f%%, base against itself %.2f%%" % ("level" if rat > -max(0.01, aa) else "SLOWER", 100 * rat, 100 * aa)
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
