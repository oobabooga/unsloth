#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_8.py --work DIR: what do rows 592 (third form, p592n) and 592 + 594 + 612 (set) cost small models on the matrix shader of the open source driver? gfx1151, published source of
b13656-mix-d67e382. An earlier form of 592 + 594 cost Gemma-4-E2B 4.3% of its 8K prompt and 2.0% of its writing. Rule, written before the run: a loss counts if it is larger than the
difference of base against itself in the same job and larger than 1%; it is then named in the row, per part (592 = p592n, 594 = set against p592n)."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args()
W = a.work; O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
G2B = ("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-UD-Q4_K_XL.gguf", "b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32")
Q35 = ("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4")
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
ex = cf.ThreadPoolExecutor(4); f = [ex.submit(fetch, *x) for x in (SRC, G2B, Q35, SDK)]
os.makedirs(S, exist_ok=True); os.makedirs(W + "/vksdk", exist_ok=True)
rc, o = run("tar xzf %s -C %s --strip-components=1 && cd %s && git init -q && git apply %s/tests.patch" % (f[0].result(), S, S, H), "unpack")
if rc: die("unpack", o)
cm = open(S + "/tests/CMakeLists.txt").read()   # the release archive leaves some test sources out
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
PATH = os.environ["PATH"]
if not (shutil.which("cmake") and shutil.which("ninja")): run("python3 -m venv %s/vb && %s/vb/bin/python -m pip install -q cmake ninja" % (W, W), "pip_cmake"); PATH = W + "/vb/bin:" + PATH
os.environ["PATH"] = PATH
run("tar xJf %s -C %s/vksdk --strip-components=1" % (f[3].result(), W), "sdk"); X = W + "/vksdk/x86_64"
rc, o = run("ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null || ls %s/lib/libvulkan.so* 2>/dev/null | head -1" % X, "vkloader"); VL = [l for l in o.splitlines() if "libvulkan" in l][0]
C = "/opt/rocm/lib/llvm/bin/clang" if os.path.exists("/opt/rocm/lib/llvm/bin/clang++") else None
FL = ("-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON "
      "-DGGML_OPENMP=OFF -DLLAMA_WERROR=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DLLAMA_BUILD_NUMBER=13656 -DLLAMA_BUILD_COMMIT=r234 "
      + ("-DCMAKE_C_COMPILER={C} -DCMAKE_CXX_COMPILER={C}++ " if C else "") + "'-DCMAKE_PREFIX_PATH={X}' -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR={X}/include -DVulkan_LIBRARY={VL} -DVulkan_GLSLC_EXECUTABLE={X}/bin/glslc").format(C=C, X=X, VL=VL)
rc, o = run("cmake -S %s -B %s -G Ninja %s" % (S, B, FL), "cmake")
if rc: die("cmake", o)
TG = "llama-bench"; ARM = {}
for arm, p in (("base", None), ("p592n", "p592n"), ("set", "set")):
    if p == "set":
        rc, o = run("cd %s && git apply -R %s/p592n.patch" % (S, H), "revert")
        if rc: die("revert", o)
    rc, o = run(("cd %s && git apply %s/%s.patch && " % (S, H, p) if p else "") + "nice -n 5 cmake --build %s -j $(nproc) --target %s" % (B, TG), "build_" + arm, None, 5400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm], symlinks=True)
def env(d, **k): return dict({"LD_LIBRARY_PATH": d}, **k)
K = {}
save(); g, k_ = f[1].result(), f[2].result(); V = {}; AR = [("base", "base"), ("p592n", "p592n"), ("set", "set"), ("base_aa", "base")]; Q8 = ["-ctk", "q8_0", "-ctv", "q8_0"]
CE = [("Gemma-4-E2B 512", g, ["-p", "512", "-n", "0"]), ("Gemma-4-E2B 8K", g, ["-p", "8192", "-n", "0"]), ("Gemma-4-E2B at 8K", g, ["-p", "512", "-n", "128", "-d", "8192"]), ("Gemma-4-E2B at 32K", g, ["-p", "512", "-n", "64", "-d", "32768"]), ("Qwen3.5-4B 8K", k_, ["-p", "8192", "-n", "0"] + Q8), ("Qwen3.5-4B at 8K", k_, ["-p", "512", "-n", "64", "-d", "8192"] + Q8)]
for r in range(a.rounds):
    for tag, arm in AR[r % 4:] + AR[:r % 4]:
        for nm, m, ar in CE:
            rc, o = run([ARM[arm] + "/llama-bench", "-m", m, "-ngl", "99", "-fa", "1", "-r", "2", "-ub", "512", "-o", "jsonl", "-dev", "Vulkan0"] + ar, "bench_%s_%s_%d" % (nm.replace(" ", "_"), tag, r), env(ARM[arm], **K.get(arm, {})), 1800)
            if rc: R.setdefault("bench_fail", []).append("%s %s rc %s %s" % (nm, tag, rc, o[-200:]))
            for l in o.splitlines():
                if l.startswith("{"): j = json.loads(l); V.setdefault(nm + (" writing" if j["n_gen"] else " prompt"), {}).setdefault(tag, []).append(j["avg_ts"])
    R["bench"] = {k: {x: [round(z, 2) for z in y] for x, y in v.items()} for k, v in V.items()}; save()
J = {}; gm = {}
for k, v in V.items():
    m = {x: statistics.median(y) for x, y in v.items()}; b = statistics.median(v["base"] + v["base_aa"]); aa = abs(m["base_aa"] / m["base"] - 1)
    J["speed " + k] = ", ".join("%s %+.2f%%" % (x, 100 * (m[x] / b - 1)) for x in ("p592n", "set") if x in m) + ", base against itself %.2f%%" % (100 * aa)
    for x in ("p592n", "set"): gm.setdefault((x, k.split()[-1]), []).append(m[x] / b)
J["geometric mean"] = {"%s %s" % k: round(statistics.geometric_mean(v), 4) for k, v in gm.items()}
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
