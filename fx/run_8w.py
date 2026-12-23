#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_8w.py --work DIR: do replies of Gemma-4 get worse on the Vulkan attention shaders? gfx1151, published source of b13656-mix-d67e382 (today) against today + rows 592, 594, 612 (fixed; row 603 crashes this driver and is left out). At the end: speed of Gemma-4-E2B.
The first test of this kind (run_z, raw text) could not see small effects: on raw text the 12B and 26B are so unstable that two correct CPU builds differ by a KLD of 0.7 to 1.0.
Here: real chats about 8K tokens (three) and 32K tokens (one). The CPU (32 bit K/V, no attention op) writes a greedy reply of up to 192 tokens, every other build is fed the same reply token
by token. Compared: the logits behind every token of the reply.
Rules, written before the run:
 noise = the larger KLD of the two paths without the 16 bit totals (Vulkan without the attention op; CPU with it, 8K only).
 worse = today's KLD above twice the noise. Then replies change more than between two correct builds; the count of changed first choices says how often a reply takes another word.
 fixed = back to at most 1.5 times the noise. If the noise itself is above 0.05 the cell says nothing and is reported as such."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args()
W = a.work.replace("\\", "/"); O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
G2B = ("https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/resolve/0314792d7f1f7e229411f620751375812bb9faf2/gemma-4-E2B-it-UD-Q4_K_XL.gguf", "b52f438017efaec5debf1c0d8be690571e212a07c312f1102bbce927258cfc32")
G12 = ("https://huggingface.co/unsloth/gemma-4-12b-it-GGUF/resolve/fc034cfff751157913579611efad8462ac1be606/gemma-4-12b-it-UD-Q4_K_XL.gguf", "90fd944d227e9d9b68e7e2c7d5b57b79d4c66ed521b0919fbbd932cf834f6f8e")
G26 = ("https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c")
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
ex = cf.ThreadPoolExecutor(5); f = [ex.submit(fetch, *x) for x in (SRC, G2B, G12, G26, SDK)]
S1 = W + "/s1"; os.makedirs(S1, exist_ok=True)
with tarfile.open(f[0].result()) as tf: tf.extractall(S1)
os.rename(S1 + "/llama.cpp-" + TAG, S)
G = ["git", "-C", S, "-c", "core.autocrlf=false"]; run(G + ["init", "-q"], "init"); rc, o = run(G + ["apply", "--ignore-whitespace", H + "/tests.patch"], "unpack")
if rc: die("unpack", o)
p_ = S + "/tests/CMakeLists.txt"; c_ = open(p_).read(); assert "-mavx2 -mfma -mf16c" in c_; open(p_, "w").write(c_.replace("-mavx2 -mfma -mf16c", "/arch:AVX2 /DNOMINMAX"))
cm = open(S + "/tests/CMakeLists.txt").read()   # the release archive leaves some test sources out
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
VK = W.replace("/", "\\") + "\\vksdk"; run([f[4].result(), "--root", VK, "--accept-licenses", "--default-answer", "--confirm-command", "install"], "sdk")
if not os.path.exists(VK + "/Bin/glslc.exe"): die("no glslc", "")
pf = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"); ip = subprocess.run([pf + r"\Microsoft Visual Studio\Installer\vswhere.exe", "-latest", "-products", "*", "-property", "installationPath"], capture_output=True, text=True).stdout.strip()
vc = (ip or pf + r"\Microsoft Visual Studio\2022\BuildTools") + r"\VC\Auxiliary\Build\vcvars64.bat"; log("vcvars", vc)
for l in subprocess.run('cmd /c ""%s" >nul 2>&1 && set"' % vc, capture_output=True, text=True, shell=True).stdout.splitlines():
    if "=" in l: k_, v_ = l.split("=", 1); os.environ[k_] = v_
os.environ["VULKAN_SDK"] = VK; os.environ["PATH"] = VK + "\\Bin;" + os.environ["PATH"]
rc, o = run(["cmake", "-S", S, "-B", B, "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_VULKAN=ON", "-DGGML_NATIVE=OFF", "-DGGML_AVX2=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DLLAMA_BUILD_EXAMPLES=OFF",
             "-DGGML_OPENMP=OFF", "-DCMAKE_PREFIX_PATH=" + VK, "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl", "-DLLAMA_BUILD_NUMBER=13656", "-DLLAMA_BUILD_COMMIT=r234"], "cmake")
if rc: die("cmake", o)
TG = "fa_ref llama-bench"; ARM = {}
for arm, p in (("base", None), ("fix", "fix")):
    if p:
        rc, o = run(G + ["apply", "--ignore-whitespace", "%s/%s.patch" % (H, p)], "apply_" + arm)
        if rc: die("apply " + arm, o)
    rc, o = run(["cmake", "--build", B, "-j", str(max(4, (os.cpu_count() or 16) - 4)), "--target"] + TG.split(), "build_" + arm, None, 5400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm])
def env(d, **k): return dict({"R234_ARM": d}, **k)
txt = W + "/text.txt"; open(txt, "w", encoding="utf-8", newline="\n").write("\n".join(open(p, encoding="utf-8", errors="replace").read() for p in sorted(glob.glob(S + "/docs/**/*.md", recursive=True) + glob.glob(S + "/tools/**/README.md", recursive=True) + glob.glob(S + "/src/*.cpp")))[:900000])
D8 = "8192:0,8192:12000,8192:60000"; DA = D8 + ",32768:90000"
AR = [("cpu reference", "base", "cpu", "0", "f32", {}), ("cpu attention op", "base", "cpu", "1", "f16", {}), ("vulkan without the op", "base", "gpu", "0", "f16", {}), ("today", "base", "gpu", "1", "f16", {}), ("fixed", "fix", "gpu", "1", "f16", {}), ("today Q8_0", "base", "gpu", "1", "q8_0", {}), ("fixed Q8_0", "fix", "gpu", "1", "q8_0", {})]
J = {}
for nm, m in (("12B", f[2]), ("26B", f[3]), ("E2B", f[1])):
    m = m.result(); F = []
    for tag, arm, dev, fa, ty, k in AR:
        x = W + "/dl/ch_%s_%s" % (nm, tag.replace(" ", "_")); a0 = time.time()
        rc, o = run([ARM[arm] + "/fa_ref.exe", "chat", m, txt, dev, fa, ty, W + "/dl/reply_" + nm, x, D8 if tag == "cpu attention op" else DA], "chat_%s_%s" % (nm, tag.replace(" ", "_")), env(ARM[arm], **k), 7000)
        if tag == "cpu reference": R.setdefault("replies", {})[nm] = pick(o, "CHAT "); log(nm, *R["replies"][nm], sep="\n")
        if rc: R.setdefault("fail", []).append("%s %s rc %s %s" % (nm, tag, rc, o[-300:])); log(R["fail"][-1]); continue
        F.append((tag, x)); R.setdefault("seconds", {})[nm + " " + tag] = round(time.time() - a0)
    K = {}
    for c in range(4):
        G_ = [(t, x) for t, x in F[1:] if os.path.exists("%s.%d" % (x, c))]
        rc, o = run([ARM["base"] + "/fa_ref.exe", "quality", "%s.%d" % (F[0][1], c)] + ["%s.%d" % (x, c) for t, x in G_], "quality_%s_%d" % (nm, c), env(ARM["base"]), 3000)
        for (t, x), l in zip(G_, pick(o, "QUALITY")):
            m_ = re.search(r"mean (\S+) max (\S+) \| other first choice (\d+) of (\d+)", l); K.setdefault("8K" if c < 3 else "32K", {}).setdefault(t, []).append([float(m_[1]), float(m_[2]), int(m_[3]), int(m_[4])])
        for t, x in F:
            if os.path.exists("%s.%d" % (x, c)): os.remove("%s.%d" % (x, c))
    for n, T in K.items():
        S_ = {t: {"KLD": sum(z[0] * z[3] for z in v) / sum(z[3] for z in v), "max": max(z[1] for z in v), "other first choice": "%d of %d" % (sum(z[2] for z in v), sum(z[3] for z in v))} for t, v in T.items()}; nz = max(S_[t]["KLD"] for t in ("cpu attention op", "vulkan without the op") if t in S_)
        R.setdefault("chat", {})["%s %s" % (nm, n)] = S_; log(nm, n, *["%-26s KLD %.3e max %.2e other first choice %s" % (t, z["KLD"], z["max"], z["other first choice"]) for t, z in S_.items()], sep="\n")
        if "today" not in S_: continue
        J["%s %s" % (nm, n)] = {"noise": nz, **{t + " / noise": round(z["KLD"] / nz, 2) for t, z in S_.items() if t[:5] in ("today", "fixed")}, "verdict": "says nothing, noise above 0.05" if nz > 0.05 else "replies change more than between correct builds" if S_["today"]["KLD"] > 2 * nz else "no effect on replies"}
    save()
V = {}; g = f[1].result(); AR = [("base", "base"), ("fix", "fix"), ("base_aa", "base")]
CE = [("Gemma-4-E2B 512", g, ["-p", "512", "-n", "0"]), ("Gemma-4-E2B 8K", g, ["-p", "8192", "-n", "0"]), ("Gemma-4-E2B at 8K", g, ["-p", "512", "-n", "128", "-d", "8192"])]
for r in range(a.rounds):
    for tag, arm in AR[r % 3:] + AR[:r % 3]:
        for nm, m, ar in CE:
            rc, o = run([ARM[arm] + "/llama-bench.exe", "-m", m, "-ngl", "99", "-fa", "1", "-r", "2", "-ub", "512", "-o", "jsonl", "-dev", "Vulkan0"] + ar, "bench_%s_%s_%d" % (nm.replace(" ", "_"), tag, r), env(ARM[arm]), 1800)
            if rc: R.setdefault("bench_fail", []).append("%s %s rc %s %s" % (nm, tag, rc, o[-200:]))
            for l in o.splitlines():
                if l.startswith("{"): j = json.loads(l); V.setdefault(nm + (" writing" if j["n_gen"] else " prompt"), {}).setdefault(tag, []).append(j["avg_ts"])
    R["bench"] = {k: {x: [round(z, 2) for z in y] for x, y in v.items()} for k, v in V.items()}; save()
for k, v in V.items():
    m = {x: statistics.median(y) for x, y in v.items()}; b = statistics.median(v["base"] + v["base_aa"]); J["speed " + k] = "fix %+.2f%%, base against itself %.2f%%" % (100 * (m["fix"] / b - 1), 100 * abs(m["base_aa"] / m["base"] - 1))
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
