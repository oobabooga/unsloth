#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""bld638.py WORK: build only. The published source of b13656-mix-852f67f with pin.patch (rows 635 and 638) for gfx1201 with the release compiler: server, ROCm library, operator tests. The files go to a Radeon card; no model, no GPU use here."""
import concurrent.futures as cf, glob, hashlib, json, os, re, shutil, statistics as st, subprocess, sys, tarfile, time, traceback
import xe, vks as V
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.abspath(sys.argv[1]); O = V.OUT = os.path.join(W, "out"); log = xe.log; DRY = os.environ.get("DRY638")
ROUNDS = int(os.environ.get("ROUNDS", "4")); STUDIO = "0a895c4fbc4bb91664cb97c6c6db8849b78cbb60"
REL = "https://github.com/unslothai/llama.cpp/releases/download/b13656-mix-852f67f/"
PKG = ("app-b13656-mix-852f67f-linux-x64-rocm-gfx1151.tar.gz", "5aa63e61c34433f0e1b88c9f57748bcf8f33877193ffdd6a0574a2f33669f55f"); SRC = ("llama.cpp-source-b13656-mix-852f67f.tar.gz", "0359c40da3178c90882190a338a4721f06010beaee6e723cf98af24d6bdba358")
ROCM = "https://nightly.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.3.0a20261128.tar.gz"; CLANG = b"d196b6e0be625ae654e4d7e06bbeba0e380b51f4"
void, bad, C, S = [], [], [], []; dl = lambda n: os.path.join(W, "dl", n)


def main():
    os.makedirs(O, exist_ok=True); os.makedirs(os.path.join(W, "dl"), exist_ok=True)
    if not V.fetch(REL + SRC[0], dl(SRC[0]), SRC[1])[0] or not V.fetch(ROCM, dl("rocm.tgz"), None)[0]: void.append("download"); return
    R = os.path.join(W, "rocm"); os.makedirs(R)
    if V.run(["tar", "xzf", dl("rocm.tgz"), "-C", R], O + "/untar.log"): void.append("rocm"); return
    if not os.path.isdir(R + "/lib/llvm"): R = os.path.dirname(os.path.dirname(glob.glob(R + "/*/lib/llvm")[0]))
    e = dict(os.environ, ROCM_PATH=R, HIP_PATH=R); D0 = os.path.join(W, "src"); tarfile.open(dl(SRC[0])).extractall(D0); D0 = os.path.join(D0, os.listdir(D0)[0]); c = R + "/lib/llvm/bin/clang"; D = os.path.join(W, "build_gfx1201"); t = time.time()
    fl = ("-G Ninja -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DGGML_CCACHE=OFF -DGGML_HIP=ON -DGGML_OPENMP=OFF "
          "-DGGML_CUDA_FORCE_CUBLAS=OFF -DGGML_RPC=ON -DGGML_HIP_ROCWMMA_FATTN=OFF -DGGML_NATIVE=OFF -DGGML_STATIC=OFF -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON").split() + ["-DGPU_TARGETS=gfx1201", "-DCMAKE_PREFIX_PATH=" + R, "-DCMAKE_HIP_COMPILER_ROCM_ROOT=" + R, "-DCMAKE_CXX_FLAGS=-I%s/include" % R, "-DCMAKE_C_COMPILER=" + c, "-DCMAKE_CXX_COMPILER=" + c + "++", "-DCMAKE_HIP_COMPILER=" + c + "++"]
    for n, cmd in (("patch", ["patch", "-p1", "-d", D0, "-i", HERE + "/pin.patch"]), ("cmake", ["cmake", "-S", D0, "-B", D] + fl), ("build", ["cmake", "--build", D, "--target", "ggml-hip", "llama-server", "test-backend-ops", "test-flash-attn-window", "-j", str(os.cpu_count() or 16)])):
        if V.run(cmd, O + "/%s.log" % n, env=e): void.append(n); return
    z = open(os.path.realpath(D + "/bin/libggml-hip.so"), "rb").read(); C.append("- built in %.0f s, sha256 %s, switches in it %s, skip switch %s, release compiler %s" % (time.time() - t, hashlib.sha256(z).hexdigest()[:16], [k in z for k in (b"GGML_HIP_FA_128_BANDED", b"GGML_HIP_MOE_FFN_SITU")], b"GGML_HIP_FA_SKIP_MASKED" in z, CLANG in z))
    if V.run(["bash", "-c", "cd %s/bin && strip --strip-debug llama-server test-backend-ops test-flash-attn-window 2>/dev/null; tar cf - llama-server test-backend-ops test-flash-attn-window lib*.so* | xz -T0 -6 > %s/bin638n_gfx1201.txz" % (D, O)], O + "/tar.log"): void.append("tar")


def flush():
    open(O + "/CHECKS.md", "w").write("\n".join(["# Build for gfx1201", "void: %s" % void, "failed: %s" % bad, ""] + C) + "\n")


if __name__ == "__main__":
    try: main()
    except Exception: void.append("stopped: " + traceback.format_exc()[-700:])
    finally: flush(); print(open(O + "/CHECKS.md").read(), flush=True)
