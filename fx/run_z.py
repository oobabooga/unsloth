#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_z.py --work DIR: do replies get worse? Rows 603 (scalar Vulkan attention), 594 and 592 on gfx1151, published source of b13656-mix-d67e382 (base) against base + all three fixes.
Reference: the CPU with 32 bit K/V and without the attention op. Rows: the last 256 of 8,192 and of 32,768 tokens of a real text (documentation and source code), Studio's sliding window setting.
Rules, written before the run:
 noise   = the larger KLD of the two paths without the 16 bit totals (Vulkan without the attention op, CPU with it).
 worse   = today's build has more than twice the KLD of that noise, AND the loss on the real next token is higher by more than two standard errors: replies get worse. Only the first: the
           distribution moves, but the text did not become less likely; say exactly that. Neither: no effect on replies measured.
 fixed   = the fixed build is back at not more than 1.5 times the noise."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args()
W = a.work; O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
G2B = ("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-UD-Q4_K_XL.gguf", "b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32")
G12 = ("https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-UD-Q4_K_XL.gguf", "90fd944d227e9d9b68e7e2c7d5b57b79d4c66ed521b0919fbbd932cf834f6f8e")
G26 = ("https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c")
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
ex = cf.ThreadPoolExecutor(5); f = [ex.submit(fetch, *x) for x in (SRC, G2B, G12, G26, SDK)]
os.makedirs(S, exist_ok=True); os.makedirs(W + "/vksdk", exist_ok=True)
rc, o = run("tar xzf %s -C %s --strip-components=1 && cd %s && git init -q && git apply %s/tests.patch" % (f[0].result(), S, S, H), "unpack")
if rc: die("unpack", o)
cm = open(S + "/tests/CMakeLists.txt").read()   # the release archive leaves some test sources out
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
PATH = os.environ["PATH"]
if not (shutil.which("cmake") and shutil.which("ninja")): run("python3 -m venv %s/vb && %s/vb/bin/python -m pip install -q cmake ninja" % (W, W), "pip_cmake"); PATH = W + "/vb/bin:" + PATH
os.environ["PATH"] = PATH
run("tar xJf %s -C %s/vksdk --strip-components=1" % (f[4].result(), W), "sdk"); X = W + "/vksdk/x86_64"
rc, o = run("ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null || ls %s/lib/libvulkan.so* 2>/dev/null | head -1" % X, "vkloader"); VL = [l for l in o.splitlines() if "libvulkan" in l][0]
C = "/opt/rocm/lib/llvm/bin/clang" if os.path.exists("/opt/rocm/lib/llvm/bin/clang++") else None
FL = ("-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON "
      "-DGGML_OPENMP=OFF -DLLAMA_WERROR=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DLLAMA_BUILD_NUMBER=13656 -DLLAMA_BUILD_COMMIT=r234 "
      + ("-DCMAKE_C_COMPILER={C} -DCMAKE_CXX_COMPILER={C}++ " if C else "") + "'-DCMAKE_PREFIX_PATH={X}' -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR={X}/include -DVulkan_LIBRARY={VL} -DVulkan_GLSLC_EXECUTABLE={X}/bin/glslc").format(C=C, X=X, VL=VL)
rc, o = run("cmake -S %s -B %s -G Ninja %s" % (S, B, FL), "cmake")
if rc: die("cmake", o)
TG = "fa_ref"; ARM = {}
for arm, p in (("base", None), ("fix", "fix")):
    rc, o = run(("cd %s && git apply %s/%s.patch && " % (S, H, p) if p else "") + "nice -n 5 cmake --build %s -j $(nproc) --target %s" % (B, TG), "build_" + arm, None, 5400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm], symlinks=True)
def env(d, **k): return dict({"LD_LIBRARY_PATH": d}, **k)
txt = W + "/text.txt"; open(txt, "w", encoding="utf-8", newline="\n").write("\n".join(open(p, encoding="utf-8", errors="replace").read() for p in sorted(glob.glob(S + "/docs/**/*.md", recursive=True) + glob.glob(S + "/tools/**/README.md", recursive=True) + glob.glob(S + "/src/*.cpp")))[:900000])
NC = {"GGML_VK_DISABLE_COOPMAT": "1"}; T0FF = {"GGML_VK_DISABLE_FA_KV_TOTALS": "1"}
AR = [("cpu reference", "base", "cpu", "0", "f32", {}), ("cpu attention op", "base", "cpu", "1", "f16", {}), ("vulkan without the op", "base", "gpu", "0", "f16", {}), ("today", "base", "gpu", "1", "f16", {}), ("fixed", "fix", "gpu", "1", "f16", {}), ("today, no matrix unit", "base", "gpu", "1", "f16", NC), ("fixed, no matrix unit", "fix", "gpu", "1", "f16", NC)]
for nm, m in (("E2B", f[1]), ("12B", f[2]), ("26B", f[3])):
    m = m.result(); F = {}
    for tag, arm, dev, fa, ty, k in AR:
        x = W + "/dl/rp_%s_%s" % (nm, tag.replace(" ", "_")); t = "8192" if tag == "cpu attention op" and nm != "E2B" else "8192,32768"; a0 = time.time()
        rc, o = run([ARM[arm] + "/fa_ref", "reply", m, txt, dev, fa, ty, x, t], "reply_%s_%s" % (nm, tag.replace(" ", "_")), env(ARM[arm], **k), 5000)
        if rc: R.setdefault("fail", []).append("%s %s rc %s %s" % (nm, tag, rc, o[-300:])); log(R["fail"][-1]); continue
        F[tag] = x; R.setdefault("seconds", {})[nm + " " + tag] = round(time.time() - a0)
    for n in ("8192", "32768"):
        G_ = [F[t] + "." + n for t in F if t != "cpu reference" and os.path.exists(F[t] + "." + n)]
        rc, o = run([ARM["base"] + "/fa_ref", "quality", F["cpu reference"] + "." + n] + G_, "quality_%s_%s" % (nm, n), env(ARM["base"]), 3000); R.setdefault("quality", {})["%s %s" % (nm, n)] = [l.replace(W + "/dl/rp_", "") for l in pick(o, "QUALITY")]; log(nm, n, *R["quality"]["%s %s" % (nm, n)], sep="\n")
    for x in F.values():
        for n in ("8192", "32768"):
            if os.path.exists(x + "." + n): os.remove(x + "." + n)
    save()
J = {}
for k, L in R["quality"].items():
    D = {re.sub(r"\.\d+ .*", "", l.split("|")[0].split("QUALITY ")[1].split("_", 1)[1]).strip(): l for l in L}; kl = {t: float(re.search(r"mean (\S+)", l)[1]) for t, l in D.items()}; ch = {t: [float(z) for z in re.search(r"change (\S+) \+- (\S+)", l).groups()] for t, l in D.items()}
    nz = max(v for t, v in kl.items() if t in ("cpu_attention_op", "vulkan_without_the_op")); c = ch["today"]
    J[k] = {"noise": nz, "today / noise": round(kl["today"] / nz, 2), "fixed / noise": round(kl["fixed"] / nz, 2), "loss change today": c, "loss change fixed": ch["fixed"], "verdict": ("replies get worse" if c[0] > 2 * c[1] else "the distribution moves, the text is not less likely") if kl["today"] > 2 * nz else "no effect measured"}
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
