#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""run_11w.py --work DIR: test-flash-attn-causal on a Radeon with RDNA3 matrix units and Vulkan. gfx1151, published source of b13656-mix-d67e382 + the change that adds the test.
Rules, written before the run:
 r301 (test without the change): 36 Vulkan shapes fail, else VOID.
 new: exit 0, one line "known error, 36 shapes not counted (rounding of masked values, up to N half precision steps)", N at most half of the limit of 8, else the limit is set again.
 no_matrix (GGML_VK_DISABLE_COOPMAT=1): no such line, all shapes counted, 0 failed.
 mutant (each row sees one later token): every Vulkan shape FAILS and counts, no such line. A leak that is not rounding must not hide behind the known error.
 repaired (shaders that keep masked values out): no such line, all shapes counted, 0 failed."""
import argparse, concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics, subprocess, sys, tarfile, time, urllib.request
H = os.path.dirname(os.path.abspath(__file__)); ap = argparse.ArgumentParser(); ap.add_argument("--work", required=True); ap.add_argument("--rounds", type=int, default=3); a = ap.parse_args()
W = a.work.replace("\\", "/"); O = W + "/out"; S = W + "/fxsrc"; B = W + "/b"; os.makedirs(O, exist_ok=True); R = {}; T0 = time.time()
for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"): os.environ.pop(k, None)
def log(*x, sep=" "): print("%6.0f" % (time.time() - T0), *x, sep=sep, flush=True)
def save(): json.dump(R, open(O + "/summary.json", "w"), indent=1)
TAG = "b13656-mix-d67e382"
SRC = ("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), "cfea025f7e88da881fc86a366ec18ddb645881ec3cc0451b230df17de7674b9a")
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
G = ["git", "-C", S, "-c", "core.autocrlf=false"]; run(G + ["init", "-q"], "init"); rc, o = run(G + ["apply", "--ignore-whitespace", H + "/r301.patch"], "unpack")
if rc: die("unpack", o)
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
TG = "test-flash-attn-causal"; ARM = {}
for arm, un, p in (("r301", None, None), ("new", None, "t301"), ("mutant", None, "mut301"), ("repaired", "mut301", "f592")):
    for x, q in ((["-R"], un), ([], p)):
        if q:
            rc, o = run(["git", "-C", S, "-c", "core.autocrlf=false", "apply", "--ignore-whitespace"] + x + ["%s/%s.patch" % (H, q)], "apply_%s_%s" % (arm, q))
            if rc: die("apply %s %s" % (arm, q), o)
    rc, o = run(["cmake", "--build", B, "-j", str(max(4, (os.cpu_count() or 16) - 4)), "--target"] + TG.split(), "build_" + arm, None, 5400)
    if rc: die("build " + arm, o)
    ARM[arm] = W + "/bin_" + arm; shutil.copytree(B + "/bin", ARM[arm], symlinks=True)
def env(d, **k): return dict({"R234_ARM": d}, **k)
for tag, arm, k in (("r301", "r301", {}), ("new", "new", {}), ("no_matrix", "new", {"GGML_VK_DISABLE_COOPMAT": "1"}), ("mutant", "mutant", {}), ("repaired", "repaired", {})):
    rc, o = run([ARM[arm] + "/test-flash-attn-causal.exe"], tag, env(ARM[arm], **k), 1200); L = pick(o, "later tokens change")
    R[tag] = {"rc": rc, "run": [int(z) for z in re.search(r"(\d+) run, (\d+) failed", o).groups()] if " run, " in o else o[-400:], "known": pick(o, "known error"), "Vulkan lines": len([l for l in L if l.startswith("Vulkan")]), "CPU lines": len([l for l in L if l.startswith("CPU")]),
              "steps": sorted(float(m_[1]) for m_ in (re.search(r"up to ([\d.infa]+) half", l) for l in L if l.startswith("Vulkan")) if m_)[:3], "device": pick(o, "ggml_vulkan: 0 =")}; log(tag, json.dumps(R[tag])); save()
m_ = re.search(r"known error, (\d+) shapes not counted \(rounding of masked values, up to ([\d.]+) half precision steps\)", " ".join(R["new"]["known"])); N = R["r301"]["run"][0]
J = {"control fails": R["r301"]["rc"] != 0 and R["r301"]["run"][1] == 36, "new passes": R["new"]["rc"] == 0 and bool(m_) and m_[1] == "36" and len(R["new"]["known"]) == 1 and R["new"]["run"] == [N - 36, 0], "largest rounding, limit 8": m_ and float(m_[2]),
     "counted without matrix units": R["no_matrix"]["rc"] == 0 and not R["no_matrix"]["known"] and R["no_matrix"]["run"] == [N, 0], "a real leak still fails": R["mutant"]["rc"] != 0 and not R["mutant"]["known"] and R["mutant"]["Vulkan lines"] == 36, "smallest real leak, steps": R["mutant"]["steps"][:1],
     "a repair shows": R["repaired"]["rc"] == 0 and not R["repaired"]["known"] and R["repaired"]["run"] == [N, 0]}
R["verdict"] = J; save(); print(json.dumps(J, indent=1)); print("RUN_A DONE")
