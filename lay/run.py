#!/usr/bin/env python3
"""ggml-org/llama.cpp b13559 + pin.patch (fp16 WMMA prompt kernels): build for gfx1151, gfx1100 and gfx1201, matrix op tests with the switch off and on against the CPU."""
import os, re, subprocess, sys, time
W = sys.argv[1]; O = W + "/out"; H = os.path.dirname(os.path.abspath(__file__)); S = W + "/llama"; B = W + "/build/b"; T0 = time.time(); COMMIT = "6a72ead8115d17ffe8d37bd32d49cd1135548f96"; void = []; L = ["# b13559 + fp16 WMMA prompt kernels, build and op tests"]
def run(c, log, env=None):
    r = subprocess.run(c, stdout=open(O + "/" + log, "w"), stderr=subprocess.STDOUT, env=env).returncode; print("[%4ds] rc %d %s" % (time.time() - T0, r, " ".join(c)[:150]), flush=True); return r
def done():
    L.insert(1, "void: %s" % void); open(O + "/SUMMARY.md", "w").write("\n".join(L) + "\n"); print("\n".join(L)); sys.exit(1 if void else 0)
os.makedirs(O, exist_ok=True)
if run(["git", "clone", "-q", "--depth", "1", "--branch", "b13559", "https://github.com/ggml-org/llama.cpp", S], "clone.log"): void.append("clone"); done()
got = subprocess.check_output(["git", "-C", S, "rev-parse", "HEAD"], text=True).strip(); L.append("source " + got)
if got != COMMIT or run(["git", "-C", S, "apply", H + "/pin.patch"], "patch.log"): void.append("source or patch"); done()
C = "/opt/rocm/lib/llvm/bin/clang"; N = str(os.cpu_count() or 16)
fl = ["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF", "-DLLAMA_CURL=OFF", "-DLLAMA_OPENSSL=OFF", "-DLLAMA_BUILD_UI=OFF", "-DLLAMA_USE_PREBUILT_UI=OFF", "-DLLAMA_BUILD_TESTS=ON", "-DGGML_OPENMP=OFF", "-DGGML_HIP=ON", "-DGPU_TARGETS=gfx1151;gfx1100;gfx1201", "-DCMAKE_PREFIX_PATH=/opt/rocm", "-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++", "-DBUILD_SHARED_LIBS=ON"]
if run(["cmake", "-S", S, "-B", B] + fl, "cmake.log") or run(["cmake", "--build", B, "--target", "test-backend-ops", "-j", N], "build.log"):
    void.append("build"); L += open(O + ("/build.log" if os.path.exists(O + "/build.log") else "/cmake.log"), errors="replace").read().splitlines()[-40:]; done()
L.append("build ok (gfx1151, gfx1100, gfx1201)"); fails = {}
for op in ("MUL_MAT", "MUL_MAT_ID"):
    for sw in ("0", "1"):
        n = "ops_%s_%s.log" % (op, sw); rc = run([B + "/bin/test-backend-ops", "test", "-b", "ROCm0", "-o", op], n, dict(os.environ, GGML_HIP_MMQ_F16_WMMA=sw)); t = re.sub(r"\x1b\[[0-9;]*m", "", open(O + "/" + n, errors="replace").read())
        p = re.findall(r"(\d+)/(\d+) tests passed", t); f = sorted({l.strip() for l in t.splitlines() if "FAIL" in l and op in l}); fails[op, sw] = set(f); w = [l for l in t.splitlines() if "wmma" in l.lower()][:2]
        L.append("%s switch %s: rc %d, passed %s, failing %d %s | log: %s" % (op, sw, rc, p, len(f), f[:4], w or "no line about the kernels"))
        if not p: void.append(n + " has no result")
        if sw == "1" and not w: void.append(op + ": the kernels did not report")
        if sw == "0" and w: void.append(op + ": the kernels ran with the switch off")
    new = fails[op, "1"] - fails[op, "0"]; L.append("%s failing only with the switch: %s" % (op, sorted(new) or "none"))
    if new: void.append(op + " fails with the switch")
done()
