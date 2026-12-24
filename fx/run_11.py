#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_11.py --work DIR: row 301 and its test in one build (ROCm + Vulkan). gfx1151, published source of b13656-mix-d67e382. final = the fix for the matrix unit of RDNA3 with ROCm + test-flash-attn-causal.
Rules, written before the run:
 control (test without the fix): ROCm shapes fail (18 of 36 in run 51406167112), else VOID.
 final, ROCm: exit 0, 36 ROCm + 36 CPU shapes counted, 0 failed, no line about a known error; FLASH_ATTN_EXT op tests all pass.
 final, Vulkan: exit 0, one line "known error, 36 shapes not counted (rounding of masked values, up to N half precision steps)", N at most half of the limit of 8, else the limit is set again.
 final, both: the two together. final, Vulkan without matrix units: no such line, all shapes counted, 0 failed.
 mutant (each row sees one later token): every ROCm and Vulkan shape FAILS and counts. A leak that is not rounding must not hide behind the known error.
 repaired (Vulkan shaders that keep masked values out): no such line, all shapes counted, 0 failed."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args()
W = a.work; O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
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
    open(O + "/" + name + ".log", "w").write("rc %d\n" % rc + o[-400000:]); log(name, "rc", rc, "%.0f s" % (time.time() - a0)); return rc, o
def pick(o, *p): return [l.strip()[:260] for l in o.splitlines() if any(x in l for x in p)]
def die(what, o): R["error"] = what + " " + ("\n".join(pick(o, "error:", "Error"))[:2500] or o[-1500:]); save(); log(R["error"]); sys.exit(3)
ex = cf.ThreadPoolExecutor(4); f = [ex.submit(fetch, *x) for x in (SRC, SDK)]
os.makedirs(S, exist_ok=True); os.makedirs(W + "/vksdk", exist_ok=True)
rc, o = run("tar xzf %s -C %s --strip-components=1 && cd %s && git init -q && git apply %s/final_test.patch" % (f[0].result(), S, S, H), "unpack")
if rc: die("unpack", o)
cm = open(S + "/tests/CMakeLists.txt").read()   # the release archive leaves some test sources out
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
PATH = os.environ["PATH"]
if not (shutil.which("cmake") and shutil.which("ninja")): run("python3 -m venv %s/vb && %s/vb/bin/python -m pip install -q cmake ninja" % (W, W), "pip_cmake"); PATH = W + "/vb/bin:" + PATH
os.environ["PATH"] = PATH
run("tar xJf %s -C %s/vksdk --strip-components=1" % (f[1].result(), W), "sdk"); X = W + "/vksdk/x86_64"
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
      "-DGGML_OPENMP=OFF -DLLAMA_WERROR=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DLLAMA_BUILD_NUMBER=13656 -DLLAMA_BUILD_COMMIT=r234 "
      "-DCMAKE_C_COMPILER={C} -DCMAKE_CXX_COMPILER={C}++ -DCMAKE_HIP_COMPILER={C}++ '-DCMAKE_PREFIX_PATH={RO};{X}' -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=OFF "
      "-DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR={X}/include -DVulkan_LIBRARY={VL} -DVulkan_GLSLC_EXECUTABLE={X}/bin/glslc").format(C=C, RO=RO, X=X, VL=VL)
rc, o = run("cmake -S %s -B %s -G Ninja %s" % (S, B, FL), "cmake")
if rc: die("cmake", o)
TG = "test-flash-attn-causal test-backend-ops"; ARM = {}
for arm, st in (("control", []), ("final", ["mma301", "final_code"]), ("mutant", ["mut301"]), ("repaired", ["-mut301", "f592"])):
    for q in st:
        rc, o = run(["git", "-C", S, "apply"] + (["-R"] if q[0] == "-" else []) + ["%s/%s.patch" % (H, q.lstrip("-"))], "apply_%s_%s" % (arm, q))
        if rc: die("apply %s %s" % (arm, q), o)
    rc, o = run("nice -n 5 cmake --build %s -j $(nproc) --target %s" % (B, TG), "build_" + arm, None, 2400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm], symlinks=True)
NOVK = {"GGML_VK_VISIBLE_DEVICES": "", "GGML_CUDA_FA_WMMA_256": "1"}; NOHIP = {"HIP_VISIBLE_DEVICES": "-1", "ROCR_VISIBLE_DEVICES": "-1"}; BOTH = {"GGML_CUDA_FA_WMMA_256": "1"}
def env(d, **k): return dict({"LD_LIBRARY_PATH": d + ":" + RO + "/lib"}, **k)
for tag, arm, k in (("control ROCm", "control", NOVK), ("final ROCm", "final", NOVK), ("final ROCm, as shipped", "final", {"GGML_VK_VISIBLE_DEVICES": ""}), ("final Vulkan", "final", NOHIP), ("final both", "final", BOTH), ("final Vulkan, no matrix units", "final", dict(NOHIP, GGML_VK_DISABLE_COOPMAT="1")),
                    ("mutant ROCm", "mutant", NOVK), ("mutant Vulkan", "mutant", NOHIP), ("repaired Vulkan", "repaired", NOHIP)):
    rc, o = run([ARM[arm] + "/test-flash-attn-causal"], re.sub("[^a-zA-Z]+", "_", tag), env(ARM[arm], **k), 1200); L = pick(o, "later tokens change"); m_ = re.search(r"(\d+) run, (\d+) failed", o)
    R[tag] = {"rc": rc, "run": [int(m_[1]), int(m_[2])] if m_ else o[-400:], "known": pick(o, "known error"), "lines": {b: len([l for l in L if l.startswith(b)]) for b in ("ROCm", "Vulkan", "CPU")}, "steps": sorted(float(z[1]) for z in (re.search(r"up to ([\d.]+) half", l) for l in L if not l.startswith("CPU")) if z), "device": pick(o, "ggml_vulkan: 0 =")}
    log(tag, json.dumps(R[tag])); save()
rc, o = run([ARM["final"] + "/test-backend-ops", "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT"], "ops_rocm", env(ARM["final"], **NOVK), 2400); R["ops"] = [rc] + pick(o, "tests passed") + pick(o, "FAIL")[:6]; log(R["ops"])
KN = "Vulkan with RDNA3 matrix units: known error, 36 shapes not counted"; g = lambda t: (R[t]["rc"], R[t]["run"], len(R[t]["known"])); N_ = re.search(r"up to ([\d.]+) half", " ".join(R["final Vulkan"]["known"]))
J = {"control fails on ROCm": R["control ROCm"]["rc"] != 0 and R["control ROCm"]["lines"]["ROCm"], "ROCm": g("final ROCm") == (0, [72, 0], 0), "ROCm as shipped": g("final ROCm, as shipped") == (0, [72, 0], 0), "Vulkan": g("final Vulkan") == (0, [36, 0], 1) and R["final Vulkan"]["known"][0].startswith(KN),
     "largest rounding, limit 8": N_ and float(N_[1]), "both": g("final both") == (0, [72, 0], 1), "Vulkan without matrix units": g("final Vulkan, no matrix units") == (0, [72, 0], 0), "a real leak fails": [R["mutant ROCm"]["lines"]["ROCm"] == 36, R["mutant Vulkan"]["lines"]["Vulkan"] == 36],
     "smallest real leak, steps": [R["mutant ROCm"]["steps"][:1], R["mutant Vulkan"]["steps"][:1]], "a repair shows": g("repaired Vulkan") == (0, [72, 0], 0), "ops": R["ops"][:2]}
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
