#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_w2.py --work DIR (Windows 11, AMD's own Vulkan driver): Vulkan flash attention on gfx1151, second run (the first, 51421393702, found a race in the first form of p592). Published source of
b13656-mix-d67e382 (base) + p592 (masked values) + p594 (32 bit totals, matrix shader) + p594s (32 bit totals, scalar shader).
Rules, written before the run:
 592 PASS = test-flash-attn-causal fails on the base and has 0 failures with p592 (the same input three times must give the same bits), it fails again with
     GGML_VK_DISABLE_FA_SPLIT_PAIRS=1, FLASH_ATTN_EXT op tests all pass, the speed cells lie inside max(1%, base against itself). Base not failing = VOID.
 594 PASS = error against fp64 at 32K cells at least halved for 16 and 512 tokens, not more than 1.05 times anywhere, op tests pass, speed as above.
 594s PASS = scalar shader (GGML_VK_DISABLE_COOPMAT=1), 32 bit totals in shared memory for every 2,048 cells: error at 32K cells at most a fifth and not more than
     1.05 times at 2K and 8K, KLD at 32K tokens against the matrix shader at most half, op tests pass (they hold contexts of 2,100 to 65,536 cells, sinks too),
     speed cells inside max(1%, base against itself), and the totals off (GGML_VK_DISABLE_FA_KV_TOTALS=1) give the KLD of the base again."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args()
W = a.work.replace("\\", "/"); O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
Q35 = ("https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4")
G2B = ("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-UD-Q4_K_XL.gguf", "b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32")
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
ex = cf.ThreadPoolExecutor(4); f = [ex.submit(fetch, *x) for x in (SRC, Q35, G2B, SDK)]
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
TG = "test-backend-ops test-flash-attn-causal fa_ref llama-bench"; ARM = {}
for arm, p in (("base", None), ("p592", "p592"), ("p594", "p594"), ("p594s", "p594s")):   # each on top of the one before
    if p:
        rc, o = run(G + ["apply", "--ignore-whitespace", "%s/%s.patch" % (H, p)], "apply_" + arm)
        if rc: die("apply " + arm, o)
    rc, o = run(["cmake", "--build", B, "-j", str(max(4, (os.cpu_count() or 16) - 4)), "--target"] + TG.split(), "build_" + arm, None, 5400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm])
def env(d, **k): return dict({"R234_ARM": d}, **k)
def causal(tag, d, **k):
    rc, o = run([d + "/test-flash-attn-causal.exe"], "causal_" + tag, env(d, **k), 1800); R["causal_" + tag] = [rc] + pick(o, " run, ") + pick(o, "another result")[:40] + pick(o, "later tokens")[:80]; log(tag, R["causal_" + tag][:2])
for arm, d in ARM.items(): causal(arm, d)
causal("p592_switch_off", ARM["p592"], GGML_VK_DISABLE_FA_SPLIT_PAIRS="1"); causal("base_scalar", ARM["base"], GGML_VK_DISABLE_COOPMAT="1"); causal("base_noflip", ARM["base"], GGML_VK_DISABLE_FA_FLIP="1"); causal("p594_noflip", ARM["p594"], GGML_VK_DISABLE_FA_FLIP="1")
for arm, k in (("p594s", {}), ("p594s_scalar", {"GGML_VK_DISABLE_COOPMAT": "1"})):
    rc, o = run([ARM["p594s"] + "/test-backend-ops.exe", "test", "-b", "Vulkan0", "-o", "FLASH_ATTN_EXT"], "ops_" + arm, env(ARM["p594s"], **k), 2400); R["ops_" + arm] = [rc] + pick(o, "tests passed") + pick(o, "FAIL")[:6]; log(R["ops_" + arm][:3])
save(); q, g = f[1].result(), f[2].result(); txt = W + "/text.txt"
open(txt, "w", encoding="utf-8", newline="\n").write("\n".join(open(p, encoding="utf-8", errors="replace").read() for p in sorted(glob.glob(S + "/docs/**/*.md", recursive=True) + glob.glob(S + "/tools/**/README.md", recursive=True) + glob.glob(S + "/src/*.cpp")))[:900000])
causal("p594s_scalar", ARM["p594s"], GGML_VK_DISABLE_COOPMAT="1")
for arm in ("base", "p592"):
    for nm, m, k in (("q35", q, {}), ("q35_q8", q, {"FA_Q8": "1"}), ("g2b", g, {})):
        for cut in ("101", "201", "301", "401"):   # an odd cut separates the pair (cut - 1, cut)
            rc, o = run([ARM[arm] + "/fa_ref.exe", "leak", m, txt, "512", cut], "leak_%s_%s_%s" % (nm, arm, cut), env(ARM[arm], **k), 1200); R.setdefault("leak_%s_%s" % (nm, arm), []).extend(pick(o, "LEAK other"))
        log(nm, arm, R["leak_%s_%s" % (nm, arm)])
save()
for nm, m in (("q35", q), ("g2b", g)):
    F = {}
    for tag, arm, ty, k in (("ref", "p594s", "f16", {}), ("matrix base", "base", "f16", {}), ("matrix q8_0 base", "base", "q8_0", {}), ("matrix q8_0 594", "p594", "q8_0", {}), ("scalar base", "base", "f16", {"GGML_VK_DISABLE_COOPMAT": "1"}), ("scalar 594s", "p594s", "f16", {"GGML_VK_DISABLE_COOPMAT": "1"}), ("scalar 594s off", "p594s", "f16", {"GGML_VK_DISABLE_COOPMAT": "1", "GGML_VK_DISABLE_FA_KV_TOTALS": "1"})):
        F[tag] = W + "/dl/lg_%s_%s.bin" % (nm, tag.replace(" ", "_")); rc, o = run([ARM[arm] + "/fa_ref.exe", "logits", m, txt, "32768", "256", ty, F[tag]], "logits_%s_%s" % (nm, tag.replace(" ", "_")), env(ARM[arm], **k), 1800)
        if rc: R.setdefault("kld", {})[nm + " " + tag] = "rc %d %s" % (rc, o[-300:]); F.pop(tag)
    rc, o = run([ARM["p594s"] + "/fa_ref.exe", "kld", F["ref"]] + [F[t] for t in F if t != "ref"], "kld_" + nm, env(ARM["p594s"]), 1200); R.setdefault("kld", {})[nm] = pick(o, "KLD"); log(nm, *R["kld"][nm], sep="\n")
    for x in F.values(): os.remove(x)
    save()
save()
for nm, m, ty, hd in (("q35_f16", q, "f16", "256"), ("g2b_f16", g, "f16", "512")):
    d = W + "/dl/%s.bin" % nm; rc, o = run([ARM["base"] + "/fa_ref.exe", "dump", m, txt, ty, d, "32768", hd, "2048,32768"], "dump_" + nm, env(ARM["base"]), 2400)
    if rc: R["dump_" + nm] = o[-600:]; log("no dump", nm, o[-300:]); continue
    for nq in ("1", "16", "512"):
        ar = []
        for tag, arm, k in (("base", "base", {}), ("592", "p592", {}), ("594", "p594", {}), ("scalar", "base", {"GGML_VK_DISABLE_COOPMAT": "1"}), ("scalar 594s", "p594s", {"GGML_VK_DISABLE_COOPMAT": "1"})):
            x = W + "/dl/%s_%s_%s.out" % (nm, nq, tag.replace(" ", "_")); rc, o = run([ARM[arm] + "/fa_ref.exe", "run", "Vulkan0", d, x], "farun_%s_%s_%s" % (nm, nq, tag.replace(" ", "_")), env(ARM[arm], FA_NQ=nq, **k), 900)
            if rc == 0: ar.append("%s=%s" % (tag, x))
        rc, o = run([ARM["base"] + "/fa_ref.exe", "cmp", d] + ar, "facmp_%s_%s" % (nm, nq), env(ARM["base"], FA_NQ=nq, FA_NOEMU="1", FA_STRIDE="32" if nq == "512" else "1"), 2400)
        E = {}
        for l in pick(o, "RESULT"):
            m_ = re.match(r"RESULT (\S+?)/(\d+) \| (.*?) \| gain (\S+) .*?rms (\S+) \| max (\S+)", l)
            if m_: E.setdefault("%s nq%s kv%s" % (nm, nq, m_[2]), {}).setdefault(m_[3], []).append((float(m_[5]), float(m_[4])))
        for k, v in E.items(): R.setdefault("error", {})[k] = {t: "rms %.2e worst layer %.2e gain %+.2e" % (statistics.median(y[0] for y in z), max(y[0] for y in z), statistics.median(y[1] for y in z)) for t, z in v.items()}; log(k, R["error"][k])
        save()
    os.remove(d)
V = {}; NC = {"GGML_VK_DISABLE_COOPMAT": "1"}
CE = [("q35 f16 pp2048", q, ["-p", "2048", "-n", "0", "-ub", "512"]), ("q35 q8_0 pp2048", q, ["-p", "2048", "-n", "0", "-ub", "512", "-ctk", "q8_0", "-ctv", "q8_0"]),
      ("q35 f16 at 8K", q, ["-p", "512", "-n", "32", "-ub", "512", "-d", "8192"]), ("g2b f16 pp2048", g, ["-p", "2048", "-n", "0", "-ub", "512"]), ("g2b f16 at 8K", g, ["-p", "512", "-n", "32", "-ub", "512", "-d", "8192"])]
for mode, AR in (("matrix", [("base", "base", {}), ("p592", "p592", {}), ("p594", "p594", {}), ("base_aa", "base", {})]), ("scalar", [("base", "base", NC), ("p594s", "p594s", NC), ("base_aa", "base", NC)])):
    for r in range(a.rounds):
        for tag, arm, k in AR[r % len(AR):] + AR[:r % len(AR)]:
            for nm, m, ar in CE:
                rc, o = run([ARM[arm] + "/llama-bench.exe", "-m", m, "-ngl", "99", "-fa", "1", "-r", "2", "-o", "jsonl", "-dev", "Vulkan0"] + ar, "bench_%s_%s_%s_%d" % (mode, nm.replace(" ", "_"), tag, r), env(ARM[arm], **k), 1200)
                for l in o.splitlines():
                    if l.startswith("{"): j = json.loads(l); V.setdefault(mode + " " + nm + (" writing" if j["n_gen"] else " prompt"), {}).setdefault(tag, []).append(j["avg_ts"])
        R["bench"] = {k: {x: [round(z, 2) for z in y] for x, y in v.items()} for k, v in V.items()}; save()
J = {"592 test": "VOID" if R["causal_base"][0] == 0 else "PASS" if R["causal_p592"][0] == 0 and R["causal_p594"][0] == 0 and R["causal_p592_switch_off"][0] != 0 else "FAIL", "ops": [R["ops_p594s"][:2], R["ops_p594s_scalar"][:2]]}
for k, v in V.items():
    m = {x: statistics.median(y) for x, y in v.items()}; b = statistics.median(v["base"] + v["base_aa"]); aa = abs(m["base_aa"] / m["base"] - 1)
    J["speed " + k] = ", ".join("%s %+.2f%%" % (x, 100 * (m[x] / b - 1)) for x in m if x.startswith("p")) + ", base against itself %.2f%%" % (100 * aa)
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
