#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_norm.py --work DIR: Vulkan on a real Radeon (gfx1151, RADV): the add / norm order pin, the softmax pin and row 424, in one build.
Source = published b13656-mix-d67e382 + three separate patches: row424.patch, vk-softmax.patch, vk-norm-order.patch.
Arms: base = the first two and the test of the third, pin = with the code of the third too, base2 = base again.
Rules, written before the run:
 ops   ADD_RMS_NORM fails on base (else VOID) and passes with pin; RMS_NORM, RMS_NORM_MUL_ADD, ADD, SOFT_MAX, SITU (switch 0 and 1) pass with pin.
 same  two runs of the same model with pin give the same logit file, dense and expert model.
 speed pin not more than 0.5% below base in every cell: prompts of 8K and 32K and writing, dense and expert model, median of the rounds. A cell counts only if base
       against base2 is at most 0.5%; else, or if pin is between -0.25 and -1.0%, five more rounds.
 424   Inkling 2 Mini with GGML_VK_SITU=1: 8K prompts more than 3% and more than the noise faster, writing not below max(1%, noise), same logit file, engagement line."""
import argparse, concurrent.futures as cf, hashlib, json, os, re, shutil, statistics as st, subprocess, sys, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=5); a = ap.parse_args()
W = os.path.realpath(a.work); O = W + "/out"; S = W + "/vksrc"; B = W + "/b"; D = W + "/dl"; [os.makedirs(x, exist_ok=True) for x in (O, S, D, W + "/vksdk")]; R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x): print("%6.0f" % (time.time() - T0), *x, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"; HF = "https://huggingface.co/unsloth/"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "src.tgz", "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
SDK = ("https://sdk.lunarg.com/sdk/download/1.4.370.0/linux/vulkansdk-linux-x86_64-1.4.370.0.tar.xz", "sdk.txz", None)
MD = {"dense": (HF + "Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-Q4_K_M.gguf", "dense.gguf", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
      "experts": (HF + "gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", "experts.gguf", "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c"),
      "inkling": (HF + "Inkling-2-Mini-GGUF/resolve/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-Q4_K_XL.gguf", "inkling.gguf", "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3")}
WIKI = ("https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip", "wiki.zip", "ef7edb566e3e2b2d31b29c1fdb0c89a4cc683597484c3dc2517919c615435a11")
def fetch(u, n, sha):
    d = D + "/" + n
    for i in range(8):
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "bench-fetch/1.0"}), timeout=120) as r, open(d, "wb") as o:
                for b in iter(lambda: r.read(16 << 20), b""): o.write(b); h.update(b)
            if sha in (None, h.hexdigest()): log("fetched", n); return d
            log("checksum", n, h.hexdigest())
        except Exception as e: log("retry", n, repr(e)[:200]); time.sleep(10)
    raise SystemExit("DL_FAIL " + u)
def run(c, name, env=None, t=3000):
    a0 = time.time()
    try: p = subprocess.run(c if isinstance(c, list) else ["bash", "-o", "pipefail", "-c", c], capture_output=True, text=True, errors="replace", env=dict(os.environ, **(env or {})), timeout=t); out, err, rc = p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired as e: out, err, rc = "", "TIMEOUT", -99
    open(O + "/" + name + ".log", "w").write("rc %d\n" % rc + out[-300000:] + "\n--- stderr\n" + err[-300000:]); log(name, "rc", rc, "%.0f s" % (time.time() - a0)); return rc, out, err
def pick(o, *p): return [l.strip()[:260] for l in o.splitlines() if any(x in l for x in p)]
def die(what, o): R["error"] = what + " " + ("\n".join(pick(o, "error:", "Error"))[:2500] or o[-1500:]); save(); log(R["error"]); print("RUN_NORM DONE"); sys.exit(3)
ex = cf.ThreadPoolExecutor(6); f = {k: ex.submit(fetch, *v) for k, v in dict(MD, src=SRC, sdk=SDK, wiki=WIKI).items()}
rc, o, e = run("tar xzf %s -C %s --strip-components=1 && cd %s && git init -q && git apply %s/row424.patch && git apply %s/vk-softmax.patch && git apply --include='tests/*' %s/vk-norm-order.patch" % (f["src"].result(), S, S, H, H, H), "unpack")
if rc: die("unpack", o + e)
cm = open(S + "/tests/CMakeLists.txt").read()
for t in set(re.findall(r"\b(test-[\w.-]+?\.(?:cpp|c))\b", cm)) | set(re.findall(r"\b(test-backend-ops/[\w.-]+\.cpp)\b", cm)):
    if not os.path.exists(S + "/tests/" + t): os.makedirs(os.path.dirname(S + "/tests/" + t), exist_ok=True); open(S + "/tests/" + t, "w").write("int main() { return 0; }\n"); log("stub", t)
if not (shutil.which("cmake") and shutil.which("ninja")): run("python3 -m venv %s/vb && %s/vb/bin/python -m pip install -q cmake ninja" % (W, W), "pip_cmake"); os.environ["PATH"] = W + "/vb/bin:" + os.environ["PATH"]
run("tar xJf %s -C %s/vksdk --strip-components=1" % (f["sdk"].result(), W), "sdk"); X = W + "/vksdk/x86_64"
VL = [l for l in run("ls /usr/lib/x86_64-linux-gnu/libvulkan.so.1 2>/dev/null || ls %s/lib/libvulkan.so* 2>/dev/null | head -1" % X, "vkloader")[1].splitlines() if "libvulkan" in l][0]
rc, o, e = run(("cmake -S %s -B %s -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON "
      "-DGGML_OPENMP=OFF -DLLAMA_WERROR=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DLLAMA_BUILD_NUMBER=13656 -DLLAMA_BUILD_COMMIT=r233 -DGGML_VULKAN=ON -DVulkan_INCLUDE_DIR=%s/include -DVulkan_LIBRARY=%s -DVulkan_GLSLC_EXECUTABLE=%s/bin/glslc -DCMAKE_PREFIX_PATH=%s") % (S, B, X, VL, X, X), "cmake")
if rc: die("cmake", o + e)
ARM = {}
for arm in ("base", "pin"):
    if arm == "pin":
        rc, o, e = run("cd %s && git apply --exclude='tests/*' %s/vk-norm-order.patch" % (S, H), "patch_pin")
        if rc: die("patch", o + e)
    rc, o, e = run("nice -n 5 cmake --build %s -j $(nproc) --target test-backend-ops llama-bench llama-perplexity" % B, "build_" + arm, None, 3000)
    if rc: die("build " + arm, o + e)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm], symlinks=True)
ARM["base2"] = ARM["base"]; sh = {k: hashlib.sha256(open(os.path.realpath(v + "/libggml-vulkan.so"), "rb").read()).hexdigest()[:12] for k, v in ARM.items()}; R["libs"] = sh; log("libs", sh)
if sh["base"] == sh["pin"]: die("both arms have the same Vulkan library", "")
def env(arm, **k): return dict({"LD_LIBRARY_PATH": ARM[arm], "GGML_VK_VISIBLE_DEVICES": "0"}, **k)
R["ops"] = {}
for arm, op, k in [("base", "ADD_RMS_NORM", {}), ("pin", "ADD_RMS_NORM", {})] + [("pin", x, {}) for x in ("RMS_NORM", "RMS_NORM_MUL_ADD", "ADD", "SOFT_MAX")] + [("pin", "SITU", {"GGML_VK_SITU": "0"}), ("pin", "SITU", {"GGML_VK_SITU": "1"})]:
    n = "%s %s%s" % (arm, op, k.get("GGML_VK_SITU", "")); rc, o, e = run([ARM[arm] + "/test-backend-ops", "test", "-b", "Vulkan0", "-o", op], "ops_" + n.replace(" ", "_"), env(arm, **k), 2400); m = re.search(r"(\d+)/(\d+) tests passed", o); R["ops"][n] = [rc] + ([int(m[1]), int(m[2])] if m else [0, 0]) + pick(o + e, "deterministic")[:2]; log(n, R["ops"][n]); save()
import zipfile; z = zipfile.ZipFile(f["wiki"].result()); TXT = D + "/wiki.txt"; open(TXT, "wb").write(z.read([n for n in z.namelist() if n.endswith("wiki.test.raw")][0])); M = {k: f[k].result() for k in MD}; log("models ready")
def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as g:
        for b in iter(lambda: g.read(16 << 20), b""): h.update(b)
    return h.hexdigest()[:16]
def ppl(arm, model, tag, keep=False, **k):
    L = D + "/logits_" + tag; rc, o, e = run([ARM[arm] + "/llama-perplexity", "-m", M[model], "-f", TXT, "-c", "512", "-b", "512", "-ub", "512", "--chunks", "8", "-ngl", "99", "--fit", "off", "-lv", "4", "--save-all-logits", L], "ppl_" + tag, env(arm, **k), 1800)
    r = dict(rc=rc, sha=fsha(L) if os.path.exists(L) else None, ppl=re.findall(r"PPL = ([\d.]+)", o + e)[-1:], card=bool(re.search(r"Vulkan0 model buffer", o + e)), situ=pick(o + e, "GGML_VK_SITU=")[:1])
    if not keep and os.path.exists(L): os.remove(L)
    log("ppl", tag, r); return r
R["same"] = {}
for m in ("dense", "experts"):
    d = R["same"][m] = {}
    for arm, n in (("base", 1), ("base", 2), ("pin", 1), ("pin", 2)): d["%s %d" % (arm, n)] = ppl(arm, m, "%s_%s%d" % (m, arm, n), keep=(arm, n) == ("base", 1))
    rc, o, e = run([ARM["pin"] + "/llama-perplexity", "-m", M[m], "-f", TXT, "-c", "512", "-b", "512", "-ub", "512", "--chunks", "8", "-ngl", "99", "--fit", "off", "--kl-divergence", "--kl-divergence-base", D + "/logits_%s_base1" % m], "kld_" + m, env("pin"), 1800); d["KL(base||pin)"] = re.findall(r"(Mean|Maximum)\s+KLD:\s+([-\d.]+)", o + e); log(m, d["KL(base||pin)"]); os.remove(D + "/logits_%s_base1" % m); save()
T = {}
def bench(cell, arms, args, r, envs={}):
    for n in arms[r % len(arms):] + arms[:r % len(arms)]:
        rc, o, e = run([ARM[envs.get(n, (n, {}))[0]] + "/llama-bench", "-m", M[cell], "-ngl", "99", "-fa", "1", "-b", "2048", "-ub", "512", "-r", "1", "-o", "json"] + args, "bench_%s_%s_%d" % (cell, n, r), env(envs.get(n, (n, {}))[0], **envs.get(n, (n, {}))[1]), 1500)
        for x in json.loads(o[o.index("["):]) if "[" in o else []: T.setdefault("%s %s" % (cell, "%dK prompt" % (x["n_prompt"] // 1024) if x["n_prompt"] else "writing"), {}).setdefault(n, []).append(x["avg_ts"])
def judge(c, p):
    v = T[c]; md = {n: st.median(x) for n, x in v.items()}; q = [n for n in v if n != p]; b = (md[q[0]] + md[q[1]]) / 2
    return dict(tok_s={n: round(x, 2) for n, x in md.items()}, change=round(100 * (md[p] / b - 1), 2), noise=round(100 * abs(md[q[0]] / md[q[1]] - 1), 2), rounds=len(v[p]))
for m in ("dense", "experts"):
    for r in range(a.rounds): bench(m, ["base", "pin", "base2"], ["-p", "8192,32768", "-n", "128"], r)
    J_ = {c: judge(c, "pin") for c in T if c.startswith(m)}; log(json.dumps(J_))
    if any(x["noise"] > 0.5 or -1.0 < x["change"] < -0.25 for x in J_.values()):
        for r in range(a.rounds, 2 * a.rounds): bench(m, ["base", "pin", "base2"], ["-p", "8192,32768", "-n", "128"], r)
    R["raw"] = T; save()
SI = {"off": ("pin", {"GGML_VK_SITU": "0"}), "on": ("pin", {"GGML_VK_SITU": "1"}), "off2": ("pin", {"GGML_VK_SITU": "0"})}
R["situ"] = {n: ppl("pin", "inkling", "inkling_" + n, GGML_VK_SITU=v) for n, v in (("off", "0"), ("on", "1"))}
for r in range(max(4, a.rounds - 1)): bench("inkling", ["off", "on", "off2"], ["-p", "8192", "-n", "128"], r, SI)
sp = {c: judge(c, "on" if c.startswith("inkling") else "pin") for c in T}; op = R["ops"]; full = lambda n: op[n][0] == 0 and op[n][1] == op[n][2] > 0
J = {"ADD_RMS_NORM fails without the pin": op["base ADD_RMS_NORM"][0] != 0, "op tests with the pin": {n: "%d/%d" % tuple(v[1:3]) for n, v in op.items()}, "ops pass": all(full(n) for n in op if n.startswith("pin")),
     "same graph twice, pin": {m: d["pin 1"]["sha"] == d["pin 2"]["sha"] is not None and d["pin 1"]["card"] for m, d in R["same"].items()}, "same graph twice, base": {m: d["base 1"]["sha"] == d["base 2"]["sha"] for m, d in R["same"].items()}, "KL(base||pin)": {m: d["KL(base||pin)"] for m, d in R["same"].items()},
     "speed": {c: dict(v, ok="VOID, noise" if v["noise"] > 0.5 else v["change"] >= -0.5) for c, v in sp.items() if not c.startswith("inkling")}, "row 424": {c: v for c, v in sp.items() if c.startswith("inkling")}}
q = sp["inkling 8K prompt"]; w = sp["inkling writing"]; s_ = R["situ"]
J["NORM ORDER"] = "VOID" if not J["ADD_RMS_NORM fails without the pin"] or any(v["ok"] == "VOID, noise" for v in J["speed"].values()) else "PASS" if J["ops pass"] and all(J["same graph twice, pin"].values()) and all(v["ok"] is True for v in J["speed"].values()) else "FAIL"
J["SOFTMAX"] = "PASS" if full("pin SOFT_MAX") else "FAIL"
J["ROW 424"] = "VOID" if not s_["on"]["situ"] or "enabled" not in s_["on"]["situ"][0] else "PASS" if s_["on"]["sha"] == s_["off"]["sha"] is not None and q["change"] > max(3, q["noise"]) and w["change"] >= -max(1, w["noise"]) else "FAIL"
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_NORM DONE", flush=True)
