#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_10.py --work DIR: test-flash-attn-causal on a Radeon with RDNA3 matrix units and Vulkan. gfx1151, published source of b13656-mix-d67e382 + row 301.
Rules, written before the run: with row 301 alone the test fails 36 shapes of Vulkan (control, else VOID). With the change: exit 0, exactly one line
"Vulkan with RDNA3 matrix units: known error, 36 shapes not counted (row 592)", the CPU still counted. Without matrix units (GGML_VK_DISABLE_COOPMAT=1): no such line, 36 more shapes counted, 0 failed."""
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
rc, o = run("tar xzf %s -C %s --strip-components=1 && cd %s && git init -q && git apply %s/r301.patch" % (f[0].result(), S, S, H), "unpack")
if rc: die("unpack", o)
cm = open(S + "/tests/CMakeLists.txt").read()   # the release archive leaves some test sources out
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
PATH = os.environ["PATH"]
if not (shutil.which("cmake") and shutil.which("ninja")): run("python3 -m venv %s/vb && %s/vb/bin/python -m pip install -q cmake ninja" % (W, W), "pip_cmake"); PATH = W + "/vb/bin:" + PATH
os.environ["PATH"] = PATH
run("tar xJf %s -C %s/vksdk --strip-components=1" % (f[1].result(), W), "sdk"); X = W + "/vksdk/x86_64"
rc, o = run("ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null || ls %s/lib/libvulkan.so* 2>/dev/null | head -1" % X, "vkloader"); VL = [l for l in o.splitlines() if "libvulkan" in l][0]
C = "/opt/rocm/lib/llvm/bin/clang" if os.path.exists("/opt/rocm/lib/llvm/bin/clang++") else None
FL = ("-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON "
      "-DGGML_OPENMP=OFF -DLLAMA_WERROR=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DLLAMA_BUILD_NUMBER=13656 -DLLAMA_BUILD_COMMIT=r234 "
      + ("-DCMAKE_C_COMPILER={C} -DCMAKE_CXX_COMPILER={C}++ " if C else "") + "'-DCMAKE_PREFIX_PATH={X}' -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR={X}/include -DVulkan_LIBRARY={VL} -DVulkan_GLSLC_EXECUTABLE={X}/bin/glslc").format(C=C, X=X, VL=VL)
rc, o = run("cmake -S %s -B %s -G Ninja %s" % (S, B, FL), "cmake")
if rc: die("cmake", o)
TG = "test-flash-attn-causal"; ARM = {}
for arm, p in (("r301", None), ("new", "t301")):
    rc, o = run(("cd %s && git apply %s/%s.patch && " % (S, H, p) if p else "") + "nice -n 5 cmake --build %s -j $(nproc) --target %s" % (B, TG), "build_" + arm, None, 2400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm], symlinks=True)
def env(d, **k): return dict({"LD_LIBRARY_PATH": d}, **k)
for tag, arm, k in (("r301", "r301", {}), ("new", "new", {}), ("new_no_matrix", "new", {"GGML_VK_DISABLE_COOPMAT": "1"})):
    rc, o = run([ARM[arm] + "/test-flash-attn-causal"], tag, env(ARM[arm], **k), 1200); R[tag] = [rc] + pick(o, " run, ", "known error") + ["%d lines of later tokens" % len(pick(o, "later tokens change"))] + pick(o, "ggml_vulkan: 0 ="); log(tag, *R[tag], sep="\n")
line = "Vulkan with RDNA3 matrix units: known error, 36 shapes not counted (row 592)"
n = lambda t: [int(z) for z in re.search(r"(\d+) run, (\d+) failed", "\n".join(map(str, R[t]))).groups()]
J = {"control fails": R["r301"][0] != 0 and n("r301")[1] == 36, "new passes": R["new"][0] == 0 and R["new"].count(line) == 1 and n("new") == [n("r301")[0] - 36, 0], "counted without matrix units": R["new_no_matrix"][0] == 0 and line not in R["new_no_matrix"] and n("new_no_matrix") == [n("r301")[0], 0]}
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
