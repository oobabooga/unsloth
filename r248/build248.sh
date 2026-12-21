#!/bin/bash
# build248.sh WORK: row 248 (g15 r40 40a GGML_HIP_MMVQ_MULTI) HIP build on the AMD CI gfx1151 Linux runner (or a DEGIMA pod, GFX=gfx1201).
# Public r14.2 release source llama.cpp-source-b13171-mix-036ab38.tar.gz (sha256 checked) + 40a-hip-mmvq-multi.patch (git apply --check
# first). One binary serves every arm (switch unset = stock path). Targets llama-server + test-backend-ops.
# Toolchain: /opt/rocm when it has clang++ + hip/hipblas cmake configs, else TheRock wheels (repo.amd.com gfx index).
# Writes $WORK/out/build.json, prints BUILD248_OK / BUILD248_FAIL.
set -uo pipefail
W=$1; H=$(cd "$(dirname "$0")" && pwd); O=$W/out; S=$W/src248; B=$W/build248
GFX=${GFX:-gfx1151}
URL=https://github.com/unslothai/llama.cpp/releases/download/b13171-mix-036ab38/llama.cpp-source-b13171-mix-036ab38.tar.gz
SHA=06ed75bbe9674302970743d8bc8f1d4e5c45271eff6e7c76603c2544407447a2
PSHA=0076ab6579b73ea6679fbf8f18df57eafb2b4a80083eddc23f4a01befc6bab73
mkdir -p "$O"; LOG=$O/build248.log; : > "$LOG"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
fail() { say "BUILD248_FAIL: $*"; for f in "$B.cmake.log" "$B.build.log"; do [ -s "$f" ] && { echo "== tail $f"; tail -n 80 "$f"; } | tee -a "$LOG"; done; exit 1; }
t0=$SECONDS
TGZ=$W/dl/src142.tar.gz; mkdir -p "$W/dl"
[ -s "$TGZ" ] || curl -fsSL --retry 5 -o "$TGZ" "$URL" || fail "source download"
[ "$(sha256sum "$TGZ" | cut -c1-64)" = "$SHA" ] || fail "source sha256"
[ "$(sha256sum "$H/40a-hip-mmvq-multi.patch" | cut -c1-64)" = "$PSHA" ] || fail "patch sha256"
rm -rf "$S" && mkdir -p "$S" && tar xzf "$TGZ" -C "$S" --strip-components=1 || fail untar
(cd "$S" && git init -q && git apply --check "$H/40a-hip-mmvq-multi.patch" && git apply "$H/40a-hip-mmvq-multi.patch") >> "$LOG" 2>&1 || fail "git apply"
say "source sha256 $SHA OK; 40a git apply --check OK (patch sha256 $PSHA)"
grep -q "GGML_HIP_MMVQ_MULTI engaged" "$S/ggml/src/ggml-cuda/ggml-cuda.cu" || fail "40a engagement line missing"
if ! command -v cmake >/dev/null || ! command -v ninja >/dev/null; then
  python3 -m venv "$W/venv_build" && "$W/venv_build/bin/python" -m pip install -q cmake ninja >> "$LOG" 2>&1 || fail "cmake/ninja pip"
  export PATH="$W/venv_build/bin:$PATH"
fi
if [ -x /opt/rocm/lib/llvm/bin/clang++ ] && ls /opt/rocm/lib/cmake/hip/hip-config.cmake /opt/rocm/lib/cmake/hipblas/hipblas-config.cmake >/dev/null 2>&1; then
  R=/opt/rocm; TOOL="opt_rocm $(cat /opt/rocm/.info/version 2>/dev/null)"
else
  say "no usable /opt/rocm dev toolchain; TheRock wheels for $GFX"
  python3 -m venv "$W/venv_rocm" || fail "venv_rocm"
  "$W/venv_rocm/bin/python" -m pip install -q --upgrade pip >> "$LOG" 2>&1
  "$W/venv_rocm/bin/python" -m pip install -q --index-url "https://repo.amd.com/rocm/whl/$GFX/" "rocm[libraries,devel]" >> "$LOG" 2>&1 || fail "rocm pip"
  export PATH="$W/venv_rocm/bin:$PATH"; rocm-sdk init >> "$LOG" 2>&1 || true
  R=$(rocm-sdk path --root) || fail "rocm-sdk path"; TOOL="therock_$(rocm-sdk version 2>/dev/null)"
  DL=$(dirname "$(find "$R" -name ocml.bc | head -1)"); [ -n "$DL" ] && export HIP_DEVICE_LIB_PATH=$DL
fi
export HIP_PATH=$R ROCM_PATH=$R HIP_PLATFORM=amd PATH="$R/bin:$R/lib/llvm/bin:$PATH"
say "toolchain $TOOL root $R; $($R/lib/llvm/bin/clang++ --version | head -1); GFX $GFX"
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_OPENMP=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DGGML_CCACHE=OFF '-DCMAKE_BUILD_RPATH=$ORIGIN' -DCMAKE_SKIP_BUILD_RPATH=OFF \
  -DCMAKE_C_COMPILER=$R/lib/llvm/bin/clang -DCMAKE_CXX_COMPILER=$R/lib/llvm/bin/clang++ -DCMAKE_HIP_COMPILER=$R/lib/llvm/bin/clang++ \
  -DCMAKE_PREFIX_PATH=$R -DGGML_HIP=ON -DGPU_TARGETS=$GFX -DGGML_HIP_ROCWMMA_FATTN=OFF > "$B.cmake.log" 2>&1 || fail cmake
t1=$SECONDS
nice -n 5 cmake --build "$B" -j "${NJ:-$(nproc)}" --target llama-server test-backend-ops > "$B.build.log" 2>&1 || fail "build rc=$?"
for x in llama-server test-backend-ops; do [ -x "$B/bin/$x" ] || fail "missing $x"; done
grep -a -q GGML_HIP_MMVQ_MULTI "$B/bin/libggml-hip.so" || fail "libggml-hip.so lacks GGML_HIP_MMVQ_MULTI"
cp "$B.cmake.log" "$B.build.log" "$O/" 2>/dev/null
python3 - "$O/build.json" "$B/bin" "$R/lib" "$TOOL" "$((SECONDS-t0))" "$((SECONDS-t1))" "$GFX" <<'EOF'
import json, sys
o, b, l, t, tot, bs, g = sys.argv[1:]
json.dump({"bin": b, "lib": l, "toolchain": t, "total_s": int(tot), "build_s": int(bs), "gfx": g}, open(o, "w"), indent=1)
EOF
say "BUILD248_OK total $((SECONDS-t0)) s, build $((SECONDS-t1)) s"
