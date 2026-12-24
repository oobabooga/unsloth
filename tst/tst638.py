#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""tst638.py WORK: op tests of rows 635 and 638 on one Strix Halo machine, the published source plus pin.patch, built with the release compiler. No model, no speeds.
Fixed before the run: every list passes to the end, each switch engages its own kernel and no other, the skipped cells (GGML_HIP_FA_SKIP_MASKED) keep the bits of today's kernel in the window test. Result: CHECKS.md. The ROCm library goes along for the register check.
Public files only, sha256 checked, no token."""
import concurrent.futures as cf, glob, lzma, os, re, shutil, subprocess, sys, tarfile, time, traceback
import vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out")
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-68a3149/"
PKG = ("app-b13656-mix-68a3149-linux-x64-rocm-gfx1151.tar.gz", "bbcdac0732b145ba6b15af879453e5ea723c6e12e5be9f1c9c7434147d162425"); SRC = ("llama.cpp-source-b13656-mix-68a3149.tar.gz", "4ef0e2a10f040d89be97d94bb79bbe611e1705ce9b2ddd06a66a32a1552eff91")
ROCM = "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz"; CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
SW = {k: "1" for k in ("GGML_HIP_FA_128_BANDED", "GGML_HIP_MOE_FFN_SITU", "GGML_HIP_PROMPT_GFX11", "GGML_HIP_MM_F32_WMMA")}; SK = {"GGML_HIP_FA_SKIP_MASKED": "1"}
MK = ("relative bias, 3 heads per block", "expert kernels on (GGML_HIP_MOE_FFN_SITU", "prompt attention skips")
void, bad, C, S = [], [], [], []; dl = lambda n: os.path.join(W, "dl", n)


def build(bins):
    R = os.path.join(W, "rocm"); os.makedirs(R); t = time.time()
    if V.run(["tar", "xzf", dl("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    e = dict(os.environ, ROCM_PATH=R, HIP_PATH=R); D0 = os.path.join(W, "src"); tarfile.open(dl(SRC[0])).extractall(D0); D0 = os.path.join(D0, os.listdir(D0)[0]); c = R + "/lib/llvm/bin/clang"; D = os.path.join(W, "build")
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DGPU_TARGETS=gfx1151 -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + c, "-DCMAKE_CXX_COMPILER=" + c + "++", "-DCMAKE_HIP_COMPILER=" + c + "++"]
    for n, cmd in (("patch", ["patch", "-p1", "-d", D0, "-i", HERE + "/pin.patch"]), ("cmake", ["cmake", "-S", D0, "-B", D] + fl), ("build", ["cmake", "--build", D, "--target", "ggml-hip", "llama-server", "test-backend-ops", "test-flash-attn-window", "-j", str(os.cpu_count() or 16)])):
        if V.run(cmd, O + "/%s.log" % n, env=e): void.append(n); return
    d = os.path.join(W, "bins", "k"); shutil.copytree(D + "/bin", d, symlinks=True); z = open(os.path.realpath(d + "/libggml-hip.so"), "rb").read(); bins["k"] = d
    if CLANG not in z: void.append("not the release compiler")
    C.append("- built in %.0f s, library %.1f MiB, all switches in it: %s" % (time.time() - t, len(z) / 2**20, all(k.encode() in z for k in SW if k.startswith("GGML"))))


def tests(bins):
    e0 = {k: v for k, v in os.environ.items() if not k.startswith(("GGML_", "LLAMA_"))}; e0["LD_LIBRARY_PATH"] = bins["k"] + ":" + bins["u"]; bits = {}
    for n, sw, op, want in (("window off", {}, None, (0, 0, 0)), ("window skip", SK, None, (0, 0, 1)), ("window on", SW, None, (1, 0, 0)), ("situ off", {}, "MOE_FFN_SITU", (0, 0, 0)), ("situ on", SW, "MOE_FFN_SITU", (0, 1, 0)), ("banded off", {}, "FLASH_ATTN_EXT_BANDED", (0, 0, 0)),
            ("banded on", SW, "FLASH_ATTN_EXT_BANDED", (1, 0, 0)), ("attention off", {}, "FLASH_ATTN_EXT", (0, 0, 0)), ("attention skip", SK, "FLASH_ATTN_EXT", (0, 0, 1)), ("routed products on", SW, "MUL_MAT_ID", (0, 0, 0)), ("products on", SW, "MUL_MAT", (0, 0, 0))):
        lf = "%s/t_%s.log" % (O, n.replace(" ", "_")); t0 = time.time(); rc = V.run([os.path.join(bins["k"], "test-backend-ops" if op else "test-flash-attn-window")] + (["test", "-b", "ROCm0", "-o", op] if op else ["--device", "ROCm0"]), lf, env=dict(e0, **sw), timeout=3600); t = open(lf, errors="replace").read()
        r = re.findall(r"\d+/\d+ tests passed|\d+ run, \d+ failed", t); mk = tuple(int(m in t) for m in MK); C.append("- %s: rc %d, %s, kernels in the log (attention, experts, skipped cells) %s, %.0f s" % (n, rc, r[-1] if r else "no result", mk, time.time() - t0)); flush()
        if rc: bad.append(n)
        if mk != want: void.append("%s: kernels %s, wanted %s" % (n, mk, want))
        if not op: bits[n] = dict(re.findall(r"ROCm0: (.+?)\s+error [\d.e+-]+, worst query and head [\d.e+-]+, bits (\w+)", t)); C.extend("    " + l.strip() for l in t.splitlines() if "ROCm0: " in l and "error" in l)
    a, b = bits["window off"], bits["window skip"]; C.append("- skipped cells keep the bits of today's kernel in %d of %d window cases" % (sum(b.get(k) == v for k, v in a.items()), len(a)))
    if not a or a != b: bad.append("skipped cells change bits")


def main():
    [os.makedirs(os.path.join(W, x), exist_ok=True) for x in ("dl", "bins", "out")]; bins = {}
    with cf.ThreadPoolExecutor(3) as ex:
        if not all(f.result()[0] for f in [ex.submit(V.fetch, REL + n, dl(n), s) for n, s in (PKG, SRC)] + [ex.submit(V.fetch, ROCM, dl("rocm.tgz"), None)]): void.append("download"); return
    d = os.path.join(W, "bins", "u0"); tarfile.open(dl(PKG[0])).extractall(d); bins["u"] = os.path.dirname(glob.glob(d + "/**/llama-server", recursive=True)[0]); build(bins)
    if "k" not in bins: return
    flush(); tests(bins)
    with open(os.path.realpath(bins["k"] + "/libggml-hip.so"), "rb") as i, lzma.open(O + "/libggml-hip_gfx1151.so.xz", "wb", preset=3) as o: shutil.copyfileobj(i, o)


def flush(): open(O + "/CHECKS.md", "w").write("\n".join(["# Op tests of the Inkling 2 prompt kernels on gfx1151", "void: %s" % void, "failed: %s" % bad, ""] + C) + "\n")


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-700:])
    finally: flush(); print(open(O + "/CHECKS.md").read(), flush=True)
