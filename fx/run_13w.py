#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_13w.py --work DIR: row 603, split form, alone and only for AMD's Windows driver on RDNA3 with shared memory. gfx1151, published source of b13656-mix-d67e382 (base) against base + this patch.
In the run before (rows 592 and 594 were in the same build) prompts behind 8K and 32K got 8 to 10% faster with Gemma-4-E2B and 9% with 12B at 32K.
Rules, written before the run:
 pass = all FLASH_ATTN_EXT op tests; no cell more than 1% slower beyond the base against itself; Gemma-4-E2B and 12B at least 4% faster behind 32K.
 The debug line "flash attention over N cells in M parts" has to appear with the patch for E2B and 12B, and never in today's build or with GGML_VK_DISABLE_FA_KV_TOTALS=1.
 Qwen4-35B-A3B and Qwen3.5-9B: no loss above 1% either (the switch looks at the driver, not at the model). Order in every round: today, new, today again.
 anything else = the row stays closed."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=3); a = ap.parse_args()
W = a.work.replace("\\", "/"); O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
G2B = ("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-UD-Q4_K_XL.gguf", "b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32")
G12 = ("https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-UD-Q4_K_XL.gguf", "90fd944d227e9d9b68e7e2c7d5b57b79d4c66ed521b0919fbbd932cf834f6f8e")
G26 = ("https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c")
Q4A = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", "baf836c679dd4613b4a91948a70e9aa7ca7ce4f5195083f9e46b60b6c0cd9f30")
Q4B = ("https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf", "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")
Q9 = ("https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-UD-Q4_K_XL.gguf", "6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293")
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
ex = cf.ThreadPoolExecutor(6); f = [ex.submit(fetch, *x) for x in (SRC, SDK)]
S1 = W + "/s1"; os.makedirs(S1, exist_ok=True)
with tarfile.open(f[0].result()) as tf: tf.extractall(S1)
os.rename(S1 + "/llama.cpp-" + TAG, S)
G = ["git", "-C", S, "-c", "core.autocrlf=false"]; run(G + ["init", "-q"], "init")
cm = open(S + "/tests/CMakeLists.txt").read()   # the release archive leaves some test sources out
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
VK = W.replace("/", "\\") + "\\vksdk"; run([f[1].result(), "--root", VK, "--accept-licenses", "--default-answer", "--confirm-command", "install"], "sdk")
if not os.path.exists(VK + "/Bin/glslc.exe"): die("no glslc", "")
pf = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"); ip = subprocess.run([pf + r"\Microsoft Visual Studio\Installer\vswhere.exe", "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
vc = (ip or pf + r"\Microsoft Visual Studio\2022\BuildTools") + r"\VC\Auxiliary\Build\vcvars64.bat"; log("vcvars", vc)
for l in subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True, shell=True).stdout.splitlines():
    if "=" in l: k_, v_ = l.split("=", 1); os.environ[k_] = v_
os.environ["VULKAN_SDK"] = VK; os.environ["PATH"] = VK + "\\Bin;" + os.environ["PATH"]
rc, o = run(["cmake", "-S", S, "-B", B, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DLLAMA_BUILD_EXAMPLES=OFF",
             "-DGGML_OPENMP=OFF", "-DCMAKE_PREFIX_PATH=" + VK, "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl", "-DLLAMA_BUILD_NUMBER=13656", "-DLLAMA_BUILD_COMMIT=r234"], "cmake")
if rc: die("cmake", o)
TG = "test-backend-ops llama-bench"; ARM = {}
for arm, p in (("base", None), ("fix", "fix")):
    if p:
        rc, o = run(G + ["apply", "--ignore-whitespace", "%s/%s.patch" % (H, p)], "apply_" + arm)
        if rc: die("apply " + arm, o)
    rc, o = run(["cmake", "--build", B, "-j", str(max(4, (os.cpu_count() or 16) - 4)), "--target"] + TG.split(), "build_" + arm, None, 5400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm])
def env(d, **k): return dict({"R234_ARM": d}, **k)
NC = {"GGML_VK_DISABLE_COOPMAT": "1"}; OFF = dict(NC, GGML_VK_DISABLE_FA_KV_TOTALS="1")
for tag, k in (("scalar", NC), ("as shipped", {})):
    rc, o = run([ARM["fix"] + "/test-backend-ops.exe", "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT"], "ops_" + tag.replace(" ", "_"), env(ARM["fix"], **k), 2400); R["ops_" + tag] = [rc] + pick(o, "tests passed") + pick(o, "FAIL")[:8]; log(tag, R["ops_" + tag])
save(); V = {}; AR = [("base", "base"), ("fix", "fix"), ("base_aa", "base")]; Q8 = ["-ctk", "q8_0", "-ctv", "q8_0"]; OFF = {"GGML_VK_DISABLE_FA_KV_TOTALS": "1"}
P = lambda n, d, w=0: ["-p", str(n), "-n", str(w), "-d", str(d)]; U = ["-ub", "2048"]
MO = [("Gemma-4-E2B", (G2B,), [("8K prompt", P(8192, 0)), ("16K prompt", P(16384, 0)), ("at 8K", P(512, 8192, 64)), ("at 32K", P(512, 32256, 64)), ("at 32K, batch 2048", P(2048, 30720) + U)]),
      ("Gemma-4-12B", (G12,), [("8K prompt", P(8192, 0)), ("at 8K", P(512, 8192, 32)), ("at 32K", P(512, 32256, 32)), ("at 32K, batch 2048", P(2048, 30720) + U)]),
      ("Gemma-4-26B", (G26,), [("8K prompt", P(8192, 0)), ("at 8K", P(512, 8192, 32)), ("Q8_0 at 32K", P(512, 32256, 32) + Q8)]),
      ("Qwen4-35B-A3B", (Q4A, Q4B), [("8K prompt", P(8192, 0)), ("at 8K", P(512, 8192, 32))]), ("Qwen3.5-9B", (Q9,), [("8K prompt", P(8192, 0)), ("at 8K", P(512, 8192, 32))])]
for mn, us, CE in MO:
    m = [fetch(*u) for u in us]
    for tag, arm, k in (("today", "base", {}), ("fix", "fix", {}), ("fix, switch off", "fix", OFF)):   # proof, not timed
        rc, o = run([ARM[arm] + "/llama-bench.exe", "-m", m[0], "-ngl", "99", "-fa", "1", "-r", "1", "-v", "--no-warmup", "-ub", "512", "-dev", "Vulkan0"] + P(512, 8192), "proof_%s_%s" % (mn, tag.replace(", ", "_").replace(" ", "_")), env(ARM[arm], **k), 1800)
        R.setdefault("proof", {}).setdefault(mn, {})[tag] = [rc] + pick(o, "flash attention over"); log(mn, tag, R["proof"][mn][tag])
    for r in range(a.rounds):   # today, new, today again
        for tag, arm in AR:
            for c, ar in CE:
                rc, o = run([ARM[arm] + "/llama-bench.exe", "-m", m[0], "-ngl", "99", "-fa", "1", "-r", "2", "-o", "jsonl", "-dev", "Vulkan0"] + ([] if "-ub" in ar else ["-ub", "512"]) + ar, "bench_%s_%s_%s_%d" % (mn, re.sub("[^0-9A-Za-z]+", "_", c), tag, r), env(ARM[arm]), 2400)
                if rc: R.setdefault("bench_fail", []).append("%s %s %s rc %s %s" % (mn, c, tag, rc, o[-300:])); log(R["bench_fail"][-1])
                for l in o.splitlines():
                    if l.startswith("{"): j = json.loads(l); V.setdefault("%s %s %s" % (mn, c, "writing" if j["n_gen"] else "prompt"), {}).setdefault(tag, []).append(j["avg_ts"])
        R["bench"] = {k: {x: [round(z, 2) for z in y] for x, y in v.items()} for k, v in V.items()}; save()
    for x in m: os.remove(x)
J = {"ops": [R["ops_scalar"][:2], R["ops_as shipped"][:2]], "split ran": {k: {t: len(z) - 1 for t, z in v.items()} for k, v in R["proof"].items()}, "bench_fail": len(R.get("bench_fail", []))}
for k, v in V.items():
    m = {x: statistics.median(y) for x, y in v.items()}; b = statistics.median(v["base"] + v["base_aa"]); J["speed " + k] = "fix %+.2f%%, base against itself %.2f%%" % (100 * (m["fix"] / b - 1), 100 * abs(m["base_aa"] / m["base"] - 1))
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
