#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_12w.py --work DIR: row 612 (upstream d5a02350c, 16 byte alignment of unused shared arrays) and the whole set (592, 594, 603, 612). gfx1151, published source of b13656-mix-d67e382.
Rules, written before the run:
 612 is the cause of 592  = test-flash-attn-causal fails on the base and not with p612. Same failing shapes and counts = it is not.
 612 changes values here  = any output of the attention op differs bit by bit between base and p612 (Qwen3.5-4B and Gemma-4-E2B, F16 and Q8_0, 1 / 16 / 512 tokens, 8K cells).
 612 is safe              = all FLASH_ATTN_EXT op tests, speed inside max(1%, base against itself).
 the set is right         = causal 0 failures with and without matrix cores, a2_masked exit 0, all FLASH_ATTN_EXT op tests in both modes."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args()
W = a.work.replace("\\", "/"); O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
G2B = ("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-UD-Q4_K_XL.gguf", "b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32")
Q35 = ("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4")
V_ = "1.4.363.1"; SDK = ("https://sdk.lunarg.com/sdk/download/%s/windows/vulkansdk-windows-X64-%s.exe" % (V_, V_),)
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
    try: p = subprocess.run(c, capture_output=True, text=True, errors="replace", env=dict(os.environ, **(env or {})), timeout=t); o, rc = p.stdout + "\n--- stderr\n" + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e: o, rc = "TIMEOUT " + str(e.stdout)[-3000:], -99
    open(O + "/" + name + ".log", "w").write("rc %d\n" % rc + o[-400000:]); log(name, "rc", rc, "%.0f s" % (time.time() - a0)); return rc, o
def pick(o, *p): return [l.strip()[:260] for l in o.splitlines() if any(x in l for x in p)]
def die(what, o): R["error"] = what + " " + ("\n".join(pick(o, "error:", "Error"))[:2500] or o[-1500:]); save(); log(R["error"]); sys.exit(3)
ex = cf.ThreadPoolExecutor(5); f = [ex.submit(fetch, *x) for x in (SRC, Q35, G2B, SDK)]
S1 = W + "/s1"; os.makedirs(S1, exist_ok=True)
with tarfile.open(f[0].result()) as tf: tf.extractall(S1)
os.rename(S1 + "/llama.cpp-" + TAG, S)
G = ["git", "-C", S, "-c", "core.autocrlf=false"]; run(G + ["init", "-q"], "init"); rc, o = run(G + ["apply", "--ignore-whitespace", H + "/tests.patch"], "unpack")
if rc: die("unpack", o)
p_ = S + "/tests/CMakeLists.txt"; c_ = open(p_).read(); assert "-mavx2 -mfma -mf16c" in c_; open(p_, "w").write(c_.replace("-mavx2 -mfma -mf16c", "/arch:AVX2 /DNOMINMAX"))
cm = open(S + "/tests/CMakeLists.txt").read()   # the release archive leaves some test sources out
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
VK = W.replace("/", "\\") + "\\vksdk"; run([f[3].result(), "--root", VK, "--accept-licenses", "--default-answer", "--confirm-command", "install"], "sdk")
if not os.path.exists(VK + "/Bin/glslc.exe"): die("no glslc", "")
pf = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"); ip = subprocess.run([pf + r"\Microsoft Visual Studio\Installer\vswhere.exe", "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
vc = (ip or pf + r"\Microsoft Visual Studio\2022\BuildTools") + r"\VC\Auxiliary\Build\vcvars64.bat"; log("vcvars", vc)
for l in subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True, shell=True).stdout.splitlines():
    if "=" in l: k_, v_ = l.split("=", 1); os.environ[k_] = v_
os.environ["VULKAN_SDK"] = VK; os.environ["PATH"] = VK + "\\Bin;" + os.environ["PATH"]
rc, o = run(["cmake", "-S", S, "-B", B, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DLLAMA_BUILD_EXAMPLES=OFF",
             "-DGGML_OPENMP=OFF", "-DCMAKE_PREFIX_PATH=" + VK, "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl", "-DLLAMA_BUILD_NUMBER=13656", "-DLLAMA_BUILD_COMMIT=r234"], "cmake")
if rc: die("cmake", o)
TG = "test-backend-ops test-flash-attn-causal fa_ref a2_masked llama-bench"; ARM = {}
for arm, p in (("base", None), ("p612", "p612"), ("set", "set")):   # the set on top of p612
    if p:
        rc, o = run(G + ["apply", "--ignore-whitespace", "%s/%s.patch" % (H, p)], "apply_" + arm)
        if rc: die("apply " + arm, o)
    rc, o = run(["cmake", "--build", B, "-j", str(max(4, (os.cpu_count() or 16) - 4)), "--target"] + TG.split(), "build_" + arm, None, 5400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm])
def env(d, **k): return dict({"R234_ARM": d}, **k)
def causal(tag, d, **k):
    rc, o = run([d + "/test-flash-attn-causal.exe"], "causal_" + tag, env(d, **k), 1800); R["causal_" + tag] = [rc] + pick(o, " run, ") + pick(o, "another result")[:40] + pick(o, "later tokens"); log(tag, R["causal_" + tag][:2])
NC = {"GGML_VK_DISABLE_COOPMAT": "1"}
for arm, d in ARM.items(): causal(arm, d)
causal("set_scalar", ARM["set"], **NC)
for arm in ARM: rc, o = run([ARM[arm] + "/a2_masked.exe", "Vulkan0"], "masked_" + arm, env(ARM[arm]), 1800); R["masked_" + arm] = [rc] + pick(o, "hidden_diff")[:4]; log(arm, rc)
for tag, arm, k in (("p612", "p612", {}), ("set", "set", {}), ("set_scalar", "set", NC)):
    rc, o = run([ARM[arm] + "/test-backend-ops.exe", "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT"], "ops_" + tag, env(ARM[arm], **k), 2400); R["ops_" + tag] = [rc] + pick(o, "tests passed") + pick(o, "FAIL")[:8]; log(tag, R["ops_" + tag])
save(); q, g = f[1].result(), f[2].result(); txt = W + "/text.txt"
open(txt, "w", encoding="utf-8", newline="\n").write("\n".join(open(p, encoding="utf-8", errors="replace").read() for p in sorted(glob.glob(S + "/docs/**/*.md", recursive=True) + glob.glob(S + "/src/*.cpp")))[:900000])
R["outputs"] = {}
for nm, m, hd in (("Qwen3.5-4B", q, "256"), ("Gemma-4-E2B", g, "512"), ("Gemma-4-E2B window", g, "256")):
    for ty in ("f16", "q8_0"):
        d = W + "/dl/in.bin"; rc, o = run([ARM["base"] + "/fa_ref.exe", "dump", m, txt, ty, d, "8192", hd, "8192"], "dump_%s_%s" % (nm.replace(" ", "_"), ty), env(ARM["base"]), 2400)
        if rc: R["outputs"]["%s %s" % (nm, ty)] = "no dump: " + o[-200:]; log("no dump", nm, ty); continue
        for nq in ("1", "16", "512"):
            H_ = {}
            for tag, arm in (("base", "base"), ("base again", "base"), ("p612", "p612")):
                x = W + "/dl/o.bin"; rc, o = run([ARM[arm] + "/fa_ref.exe", "run", "Vulkan0", d, x], "farun_%s_%s_%s_%s" % (nm.replace(" ", "_"), ty, nq, tag.replace(" ", "_")), env(ARM[arm], FA_NQ=nq), 900); H_[tag] = hashlib.sha256(open(x, "rb").read()).hexdigest()[:16] if rc == 0 else "rc %d" % rc
            R["outputs"]["%s %s %s tokens" % (nm, ty, nq)] = "not repeatable" if H_["base"] != H_["base again"] else "same bits" if H_["base"] == H_["p612"] else "OTHER BITS"; log(nm, ty, nq, R["outputs"]["%s %s %s tokens" % (nm, ty, nq)])
        os.remove(d)
V = {}; AR = [("base", "base"), ("p612", "p612"), ("base_aa", "base")]; CE = [("Qwen3.5-4B 2K", q, ["-p", "2048", "-n", "0"]), ("Qwen3.5-4B at 8K", q, ["-p", "512", "-n", "32", "-d", "8192"]), ("Gemma-4-E2B at 8K", g, ["-p", "512", "-n", "32", "-d", "8192"])]
for r in range(3):
    for tag, arm in AR[r % 3:] + AR[:r % 3]:
        for nm, m, ar in CE:
            rc, o = run([ARM[arm] + "/llama-bench.exe", "-m", m, "-ngl", "99", "-fa", "1", "-r", "2", "-ub", "512", "-o", "jsonl", "-dev", "Vulkan0"] + ar, "bench_%s_%s_%d" % (nm.replace(" ", "_"), tag, r), env(ARM[arm]), 1800)
            for l in o.splitlines():
                if l.startswith("{"): j = json.loads(l); V.setdefault(nm + (" writing" if j["n_gen"] else " prompt"), {}).setdefault(tag, []).append(j["avg_ts"])
R["bench"] = {k: {x: [round(z, 2) for z in y] for x, y in v.items()} for k, v in V.items()}
J = {"612 is the cause of 592": "VOID" if R["causal_base"][0] == 0 else "no, the same shapes fail" if R["causal_p612"][1:] == R["causal_base"][1:] else "look: %s against %s" % (R["causal_p612"][1], R["causal_base"][1]), "set": [R["causal_set"][:2], R["causal_set_scalar"][:2], R["masked_set"][0], R["ops_set"][:2], R["ops_set_scalar"][:2]], "612 ops": R["ops_p612"][:2], "outputs with other bits": [k for k, v in R["outputs"].items() if v != "same bits"]}
for k, v in V.items():
    m = {x: statistics.median(y) for x, y in v.items()}; b = statistics.median(v["base"] + v["base_aa"]); J["speed " + k] = "p612 %+.2f%%, base against itself %.2f%%" % (100 * (m["p612"] / b - 1), 100 * abs(m["base_aa"] / m["base"] - 1))
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
