#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_cw.py --work DIR: rows 592 (o1 r234) and 60-vk-masked-pv (a2 r60), one fault, two explanations, two fixes; Vulkan, gfx1151, published source of b13656-mix-d67e382.
 base | p592 = o1's fix (pairs in two passes, V times 0 or 1) | p592z = the same with a cleared V of +0 | a2 = 60-vk-masked-pv.patch with GGML_VK_RDNA3_MASKED_PV=1.
Rules, written before the run:
 cause   fa_cause on the base. Only columns with a visible neighbour change, also with the same sign: the pair explanation. Only changes of the sign, in every masked column: the
         negative zero. Only changes of the sign and only beside a visible neighbour: both together (a pair is rounded by the sign of its zero product).
 a fix is right = 0 failures in test-flash-attn-causal (240 shapes, the same input four times), exit 0 of a2_masked, 0 changed floats in fa_cause, all FLASH_ATTN_EXT op tests.
         The base has to fail the first two, or the comparison is VOID.
 choice  of the right ones: the higher geometric mean of the prompt cells of Gemma-4-26B and Inkling 2 against the base; inside 1% the one that writes faster; inside 1% there
         too the one with fewer changed lines."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args()
W = a.work.replace("\\", "/"); O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
G26 = ("https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c")
INK = ("https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_XL.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3")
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
ex = cf.ThreadPoolExecutor(4); f = [ex.submit(fetch, *x) for x in (SRC, G26, INK, SDK)]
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
TG = "test-backend-ops test-flash-attn-causal fa_cause a2_masked llama-bench"; ARM = {}
for arm, p in (("base", None), ("p592", "p592"), ("p592z", "p592z"), ("a2", "a2")):   # p592z on top of p592, a2 alone
    if p == "a2":
        for z in ("p592z", "p592"):
            rc, o = run(G + ["apply", "-R", "--ignore-whitespace", "%s/%s.patch" % (H, z)], "revert_" + z)
            if rc: die("revert " + z, o)
    if p:
        rc, o = run(G + ["apply", "--ignore-whitespace", "%s/%s.patch" % (H, p)], "apply_" + arm)
        if rc: die("apply " + arm, o)
    rc, o = run(["cmake", "--build", B, "-j", str(max(4, (os.cpu_count() or 16) - 4)), "--target"] + TG.split(), "build_" + arm, None, 5400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm])
def env(d, **k): return dict({"R234_ARM": d}, **k)
def causal(tag, d, **k):
    rc, o = run([d + "/test-flash-attn-causal.exe"], "causal_" + tag, env(d, **k), 1800); R["causal_" + tag] = [rc] + pick(o, " run, ") + pick(o, "another result")[:40] + pick(o, "later tokens")[:80]; log(tag, R["causal_" + tag][:2])
K = {"a2": {"GGML_VK_RDNA3_MASKED_PV": "1"}}
for arm, d in ARM.items():
    causal(arm, d, **K.get(arm, {}))
    rc, o = run([d + "/fa_cause.exe"], "cause_" + arm, env(d, **K.get(arm, {})), 1800); R["cause_" + arm] = [rc] + pick(o, "CAUSE"); log(arm, *R["cause_" + arm], sep="\n")
    rc, o = run([d + "/a2_masked.exe", "Vulkan0"], "masked_" + arm, env(d, **K.get(arm, {})), 1800); R["masked_" + arm] = [rc] + pick(o, "hidden_diff"); log(arm, *R["masked_" + arm], sep="\n"); save()
causal("p592_switch_off", ARM["p592z"], GGML_VK_DISABLE_FA_SPLIT_PAIRS="1"); causal("a2_switch_off", ARM["a2"])
for arm in ("p592z", "a2"):
    rc, o = run([ARM[arm] + "/test-backend-ops.exe", "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT"], "ops_" + arm, env(ARM[arm], **K.get(arm, {})), 2400); R["ops_" + arm] = [rc] + pick(o, "tests passed") + pick(o, "FAIL")[:6] + pick(o, "masked PV selected")[-1:]; log(R["ops_" + arm][:4])
save(); g, k_ = f[1].result(), f[2].result(); V = {}; AR = [("base", "base"), ("p592z", "p592z"), ("a2", "a2"), ("base_aa", "base")]; Q8 = ["-ctk", "q8_0", "-ctv", "q8_0"]
CE = [("Gemma-4-26B 512", g, ["-p", "512", "-n", "0"]), ("Gemma-4-26B 8K", g, ["-p", "8192", "-n", "0"]), ("Gemma-4-26B at 8K", g, ["-p", "512", "-n", "32", "-d", "8192"]), ("Inkling 2 512", k_, ["-p", "512", "-n", "0"] + Q8), ("Inkling 2 8K", k_, ["-p", "8192", "-n", "0"] + Q8), ("Inkling 2 at 8K", k_, ["-p", "512", "-n", "32", "-d", "8192"] + Q8)]
for r in range(a.rounds):
    for tag, arm in AR[r % 4:] + AR[:r % 4]:
        for nm, m, ar in CE:
            rc, o = run([ARM[arm] + "/llama-bench.exe", "-m", m, "-ngl", "99", "-fa", "1", "-r", "2", "-ub", "512", "-o", "jsonl", "-dev", "Vulkan0"] + ar, "bench_%s_%s_%d" % (nm.replace(" ", "_"), tag, r), env(ARM[arm], **K.get(arm, {})), 1800)
            if rc: R.setdefault("bench_fail", []).append("%s %s rc %s %s" % (nm, tag, rc, o[-200:]))
            for l in o.splitlines():
                if l.startswith("{"): j = json.loads(l); V.setdefault(nm + (" writing" if j["n_gen"] else " prompt"), {}).setdefault(tag, []).append(j["avg_ts"])
    R["bench"] = {k: {x: [round(z, 2) for z in y] for x, y in v.items()} for k, v in V.items()}; save()
ok = {arm: R["causal_" + arm][0] == 0 and R["masked_" + arm][0] == 0 and len(R["cause_" + arm]) == 9 and all(re.search(r"\| +0 of", l) for l in R["cause_" + arm][1:]) for arm in ARM}
J = {"base fails both tests": R["causal_base"][0] != 0 and R["masked_base"][0] != 0, "right": ok, "ops": [R["ops_p592z"][:2], R["ops_a2"][:2]]}; gm = {}
for k, v in V.items():
    m = {x: statistics.median(y) for x, y in v.items()}; b = statistics.median(v["base"] + v["base_aa"]); aa = abs(m["base_aa"] / m["base"] - 1)
    J["speed " + k] = ", ".join("%s %+.2f%%" % (x, 100 * (m[x] / b - 1)) for x in ("p592z", "a2") if x in m) + ", base against itself %.2f%%" % (100 * aa)
    for x in ("p592z", "a2"): gm.setdefault((x, k.split()[-1]), []).append(m[x] / b)
J["geometric mean"] = {"%s %s" % k: round(statistics.geometric_mean(v), 4) for k, v in gm.items()}
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
