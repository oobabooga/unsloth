#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""set.py WORK TAG SHA [bench]: published unslothai/llama.cpp source archive + row364.patch on gfx1151 ROCm. FLASH_ATTN_EXT op tests with GGML_HIP_FA_WMMA_512 on and off;
with bench also Gemma-4-26B prompts off / on / off. Public files only, sha256 checked, no token."""
import collections, concurrent.futures as cf, glob, json, os, re, statistics as st, subprocess, sys, tarfile, time, traceback
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W, TAG, SHA = os.path.abspath(sys.argv[1]), sys.argv[2], sys.argv[3]; BENCH = "bench" in sys.argv[4:]; O = V.OUT = os.path.join(W, "out"); log = V.log; SW = "GGML_HIP_FA_WMMA_512"; void, L = [], []
M = ("https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/c099eb48e663fd284577b04978a94ffccb261841/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf", os.path.join(W, "m", "g26.gguf"), "ef728c8e0c337fd1067b947af006e38a9ef2419e56feced4fd29b4bf0636e30c")


def env(on):
    e = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e.update({SW: on} if on is not None else {}); return e


def cap(cmd, lf, e):
    p = os.path.join(O, lf); rc = V.run(cmd, p, env=e, timeout=2400); return rc, open(p, encoding="utf-8", errors="replace").read()


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("out", "m")]; ex = cf.ThreadPoolExecutor(2); mf = ex.submit(V.fetch, *M) if BENCH else None
    ok, msg = V.fetch("https://github.com/unslothai/llama.cpp/releases/download/%s/llama.cpp-source-%s.tar.gz" % (TAG, TAG), os.path.join(W, "m", "s.tgz"), SHA); log(msg)
    if not ok: void.append("source"); return
    S = os.path.join(W, "src"); tarfile.open(os.path.join(W, "m", "s.tgz")).extractall(S); S = os.path.join(S, os.listdir(S)[0]); D = os.path.join(W, "build"); C = "/opt/rocm/lib/llvm/bin/clang"
    if V.run(["patch", "-p1", "-d", S, "-i", HERE + "/row364.patch"], O + "/patch.log"): void.append("patch"); return
    fl = ("-G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=ON -DGGML_OPENMP=OFF -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 -DGGML_HIP_ROCWMMA_FATTN=OFF "
          "-DCMAKE_CXX_FLAGS=-I/opt/rocm/include -DCMAKE_PREFIX_PATH=/opt/rocm -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_RPATH=$ORIGIN -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON").split() + ["-DCMAKE_C_COMPILER=" + C, "-DCMAKE_CXX_COMPILER=" + C + "++", "-DCMAKE_HIP_COMPILER=" + C + "++"]
    t = time.time()
    if V.run(["cmake", "-S", S, "-B", D] + fl, O + "/cmake.log") or V.run(["cmake", "--build", D, "-j", str(os.cpu_count() or 16), "--target", "llama-bench", "test-backend-ops", "test-fa-wmma512"], O + "/build.log"): void.append("build"); return
    log("built %.0f s" % (time.time() - t)); B = lambda n: os.path.join(D, "bin", n)
    rc, t = cap([B("test-fa-wmma512")], "cputest.log", env(None)); L.append("- table test: rc %d, %s" % (rc, t.strip().splitlines()[-1])); void.extend(["table test"] if rc else [])
    L.append("\n## FLASH_ATTN_EXT op tests"); N = {}
    for on in ("1", "0", None):
        rc, t = cap([B("test-backend-ops"), "test", "-b", "ROCm0", "-o", "FLASH_ATTN_EXT"], "ops_%s.log" % (on or "unset"), env(on)); n = N[on] = max([int(x) for x in re.findall(r"WMMA_512 launch (\d+)", t)] or [0]); line = sorted(set(re.findall(r"[^\n]*head-512 prompt attention[^\n]*", t)))[:2]
        ps = (re.findall(r"(\d+)/(\d+) tests passed", t) or [("0", "-1")])[-1]; L.append("- switch %s: rc %d, %s of %s passed, kernel launches at least %d, log line %s" % (on or "unset", rc, *ps, n, line)); log(L[-1])
        if rc or ps[0] != ps[1]: void.append("ops %s" % on); L.extend("  - " + x[:300] for x in t.splitlines() if "FAIL" in x)
    if not N["1"] or N["0"] or N[None]: void.append("switch did not select the kernel as intended: %s" % N)
    if BENCH:
        log(*mf.result()); R = collections.defaultdict(list)
        for r in range(3):
            for a in (("off", "0"), ("on", "1"), ("off again", "0"))[r % 3:] + (("off", "0"), ("on", "1"), ("off again", "0"))[:r % 3]:
                rc, t = cap([B("llama-bench"), "-m", M[1], "-ngl", "99", "-fa", "1", "-p", "8192,32768", "-n", "64", "-r", "1", "-o", "json"], "bench_%s_%d.log" % (a[0].replace(" ", "_"), r), env(a[1]))
                try: [R["prompt %d" % x["n_prompt"] if x["n_prompt"] else "decode", a[0]].append(x["avg_ts"]) for x in json.loads(t[t.index("\n[") + 1:t.rindex("]") + 1])]
                except Exception: void.append("bench %s %d rc %s" % (a[0], r, rc))  # noqa: BLE001
        L.append("\n## Gemma-4-26B UD-Q4_K_XL, F16 cache, tok/s, median of 3 (min to max)\n| test | off | on | off again |\n|---|---|---|---|")
        for k in ("prompt 8192", "prompt 32768", "decode"):
            m = st.median(R[k, "off"] or [0]) or 1; L.append("| %s | " % k + " | ".join("%.1f (%.1f to %.1f) %+.2f%%" % (st.median(v), min(v), max(v), 100 * (st.median(v) / m - 1)) if v else "-" for v in (R[k, a] for a in ("off", "on", "off again"))) + " |")


if __name__ == "__main__":
    try: main()
    except Exception: void.append("crash"); print(traceback.format_exc(), flush=True)  # noqa: BLE001
    t = "# %s + row 364 on gfx1151 ROCm\nvoid: %s\n" % (TAG, void) + "\n".join(L) + "\n"; open(O + "/SUMMARY.md", "w").write(t); print(t, flush=True)
